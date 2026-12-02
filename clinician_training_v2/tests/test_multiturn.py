"""Multi-turn chunk boundaries, selective supervision, and target accounting."""
import copy
import unittest

from clinician_training_v2.multiturn import build_multiturn_training
from clinician_training_v2.tests.test_tokenization import ChatTokenizer
from clinician_training_v2.tokenization import NoFittingExamples


def settings(**overrides):
    return {'max_context_tokens': 200, 'max_new_tokens': 32, 'context_policy': 'skip',
            'max_train_samples': None, 'seed': 5, **overrides}


def prepared(conversation='one', turns=None, retain=None):
    turns = turns or [('user', 'Question one'), ('assistant', 'Answer one'),
                      ('user', 'Question two'), ('assistant', 'Answer two')]
    messages = [{'role': role, 'content': text} for role, text in turns]
    system = {'role': 'system', 'content': 'System'}
    return [{'id': f'{conversation}-{i}', 'conversation_id': conversation,
             'group_id': f'group-{conversation}',
             'metadata': {'turn_index': i},
             'messages': [system] + copy.deepcopy(messages[:i]), 'target': message['content']}
            for i, message in enumerate(messages)
            if message['role'] == 'assistant' and i > 0 and (retain is None or i in retain)]


def supervised(batch):
    return [label for label in batch['labels'] if label != -100]


def text_tokens(text):
    return [100 + ord(char) for char in text] + [ChatTokenizer.eos_token_id]


class MultiTurnTests(unittest.TestCase):
    def test_two_replies_share_chunk_with_patient_system_and_headers_masked(self):
        rows = prepared()
        snapshot = copy.deepcopy(rows)
        batches, report, audit = build_multiturn_training(ChatTokenizer(), rows, settings())
        self.assertEqual(len(batches), 1)
        batch = batches[0]
        self.assertEqual(supervised(batch), text_tokens('Answer one') + text_tokens('Answer two'))
        self.assertEqual(batch['input_ids'], ChatTokenizer().apply_chat_template(
            batch['messages'], tokenize=True, add_generation_prompt=False))
        self.assertEqual(batch['assistant_masks'], [int(x != -100) for x in batch['labels']])
        self.assertEqual(report['selected_examples'], 2)
        self.assertEqual(report['training_chunks'], 1)
        self.assertEqual(sum(batch['assistant_masks']), report['supervised_tokens'])
        self.assertTrue(all(a['selected'] for a in audit))
        self.assertEqual(rows, snapshot)

    def test_filtered_or_review_rejected_turn_remains_context_not_target(self):
        rows = prepared(retain={3})
        batches, report, _ = build_multiturn_training(ChatTokenizer(), rows, settings())
        self.assertEqual(supervised(batches[0]), text_tokens('Answer two'))
        self.assertEqual(batches[0]['messages'][2]['content'], 'Answer one')
        self.assertEqual(report['selected_examples'], 1)

    def test_review_edits_replace_target_and_later_chunk_context(self):
        rows = prepared()
        rows[0]['target'] = 'Reviewed reply'
        batches, _, _ = build_multiturn_training(ChatTokenizer(), rows, settings())
        self.assertEqual(supervised(batches[0]), text_tokens('Reviewed reply') + text_tokens('Answer two'))
        self.assertEqual(batches[0]['messages'][2]['content'], 'Reviewed reply')
        self.assertNotIn('Answer one', str(batches[0]['messages']))

    def test_cap_selects_targets_before_chunks_and_masks_other_replies(self):
        rows = prepared()
        config = settings(max_train_samples=1)
        result = build_multiturn_training(ChatTokenizer(), rows, config)
        self.assertEqual(result, build_multiturn_training(ChatTokenizer(), list(reversed(rows)), config))
        batches, report, audit = result
        chosen = next(r for r in rows if r['id'] == report['example_ids'][0])
        self.assertEqual(supervised(batches[0]), text_tokens(chosen['target']))
        self.assertEqual(report['selected_examples'], 1)
        self.assertEqual(report['available_examples'], 2)
        self.assertEqual(sum(a['selected'] for a in audit), 1)
        self.assertEqual(report['exclusion_counts']['training_sample_limit'], 1)

    def test_whole_exchange_boundaries_repeat_system_without_overlap(self):
        batches, report, _ = build_multiturn_training(ChatTokenizer(), prepared(), settings(max_context_tokens=40))
        self.assertEqual(len(batches), 2)
        self.assertEqual(report['selected_examples'], 2)
        self.assertEqual([b['messages'][1]['content'] for b in batches], ['Question one', 'Question two'])
        for batch in batches:
            self.assertLessEqual(len(batch['input_ids']), 40)
            self.assertEqual([m['role'] for m in batch['messages']], ['system', 'user', 'assistant'])
            self.assertEqual(supervised(batch)[-1], ChatTokenizer.eos_token_id)

    def test_conversations_never_share_a_chunk(self):
        batches, report, _ = build_multiturn_training(
            ChatTokenizer(), prepared('one') + prepared('two'), settings(max_context_tokens=1000))
        self.assertEqual(len(batches), 2)
        self.assertEqual(report['patient_groups'], 2)
        self.assertEqual([c['conversation_id'] for c in report['chunks']], ['one', 'two'])

    def test_reused_conversation_ids_do_not_merge_different_source_records(self):
        first, second = prepared('first'), prepared('second')
        for source, rows in [('source1', first), ('source2', second)]:
            for row in rows:
                row['conversation_id'] = 'reused-conversation-id'
                row['metadata']['source_id'] = source
        batches, report, _ = build_multiturn_training(ChatTokenizer(), first + second, settings())
        self.assertEqual(len(batches), 2)
        self.assertEqual(report['selected_examples'], 4)

    def test_oversized_exchange_is_dropped_without_truncating_or_losing_later_target(self):
        rows = prepared(turns=[('user', 'q'), ('assistant', 'a' * 200),
                               ('user', 'next'), ('assistant', 'fine')])
        batches, report, audit = build_multiturn_training(ChatTokenizer(), rows, settings(max_context_tokens=40))
        self.assertEqual(report['available_examples'], 1)
        self.assertEqual(report['example_ids'], ['one-3'])
        self.assertEqual(audit[0]['reason'], 'latest_turn_and_target_too_long')
        self.assertEqual(supervised(batches[0]), text_tokens('fine'))
        self.assertNotIn('a' * 200, str(batches[0]['messages']))
        with self.assertRaises(NoFittingExamples):
            build_multiturn_training(ChatTokenizer(), rows[:1], settings(max_context_tokens=40))

    def test_leading_clinician_greeting_is_context_only(self):
        rows = prepared(turns=[('assistant', 'Hello'), ('user', 'Question'), ('assistant', 'Reply')])
        batches, report, _ = build_multiturn_training(ChatTokenizer(), rows, settings())
        self.assertEqual(report['selected_examples'], 1)
        self.assertEqual(supervised(batches[0]), text_tokens('Reply'))
        self.assertEqual(batches[0]['messages'][1]['content'], 'Hello')

    def test_generation_limit_does_not_reserve_training_only_space(self):
        batches, _, _ = build_multiturn_training(ChatTokenizer(), prepared(),
                                                settings(max_context_tokens=40, max_new_tokens=39))
        self.assertEqual(len(batches), 2)

    def test_incompatible_context_sensitive_template_fails(self):
        class ContextSensitive(ChatTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                tokens = super().apply_chat_template(messages, **kwargs)
                if len(messages) > 3:
                    tokens.append(999)
                return tokens
        with self.assertRaisesRegex(ValueError, 'not composable'):
            build_multiturn_training(ContextSensitive(), prepared(), settings())

    def test_missing_eos_and_control_tokens_fail(self):
        class MissingEOS(ChatTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                tokens = super().apply_chat_template(messages, **kwargs)
                if messages[-1]['role'] == 'assistant':
                    return tokens[:-2]
                return tokens
        with self.assertRaisesRegex(ValueError, 'missing.*end-of-message'):
            build_multiturn_training(MissingEOS(), prepared(), settings())
        rows = prepared()
        rows[0]['target'] = 'Bad <|im_end|> extra'
        with self.assertRaisesRegex(ValueError, 'Reserved'):
            build_multiturn_training(ChatTokenizer(), rows, settings())

    def test_bad_metadata_or_duplicate_ids_fail(self):
        rows = prepared()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            build_multiturn_training(ChatTokenizer(), rows + rows, settings())
        rows[0]['metadata']['turn_index'] = 0
        with self.assertRaisesRegex(ValueError, 'metadata'):
            build_multiturn_training(ChatTokenizer(), rows, settings())

    def test_tokenization_work_scales_with_unique_turns_not_repeated_prefixes(self):
        class CountingTokenizer(ChatTokenizer):
            processed_characters = 0
            def apply_chat_template(self, messages, **kwargs):
                self.processed_characters += sum(len(m['content']) for m in messages)
                return super().apply_chat_template(messages, **kwargs)
        turns = [(role, f'{role} {i}') for i in range(40) for role in ('user', 'assistant')]
        tokenizer = CountingTokenizer()
        batches, report, _ = build_multiturn_training(tokenizer, prepared(turns=turns), settings())
        self.assertEqual(report['selected_examples'], 40)
        # Per-exchange renders plus one final render per chunk, not every growing prefix.
        source_chars = sum(len(text) for _, text in turns) + 6 * 40
        self.assertLess(tokenizer.processed_characters, source_chars * 4)
        self.assertTrue(all(len(b['input_ids']) <= 200 for b in batches))


if __name__ == '__main__':
    unittest.main()
