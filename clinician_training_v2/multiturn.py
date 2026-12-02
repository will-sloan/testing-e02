"""Bounded conversational training with loss on eligible clinician replies only.

Reconstructs conversations from the existing prepared examples. Chunks never mix
conversations or split a user/assistant exchange. Context does not overlap chunks;
this is deliberately different from the evaluation history policy.
"""
from collections import Counter
import random

from .progress import Progress
from .tokenization import NoFittingExamples


def _render(tokenizer, messages, generation=False):
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                         add_generation_prompt=generation)


def _conversations(records):
    grouped, ids = {}, set()
    for row in records:
        if row['id'] in ids:
            raise ValueError('Duplicate training example ID in multi-turn input.')
        ids.add(row['id'])
        # Explicit conversation IDs may be reused in different source records.
        # Preparation carries source_id so those records must never be spliced.
        key = (row['conversation_id'], row['metadata'].get('source_id', ''))
        grouped.setdefault(key, []).append(row)
    for key in sorted(grouped):
        conversation_id = key[0]
        rows = sorted(grouped[key], key=lambda r: r['metadata']['turn_index'])
        longest = rows[-1]
        system = longest['messages'][0]
        if system['role'] != 'system':
            raise ValueError('Multi-turn training requires the prepared system prompt.')
        messages = [dict(m) for m in longest['messages'][1:]]
        messages.append({'role': 'assistant', 'content': longest['target']})
        targets = {}
        for row in rows:
            turn = row['metadata']['turn_index']
            if (type(turn) is not int or turn < 1 or turn in targets or
                    len(row['messages']) != turn + 1 or row['messages'][0] != system or
                    row['group_id'] != longest['group_id'] or
                    messages[turn]['role'] != 'assistant' or
                    row['messages'][-1] != messages[turn - 1] or
                    messages[turn - 1]['role'] != 'user'):
                raise ValueError('Inconsistent prepared conversation/turn metadata for multi-turn training.')
            targets[turn] = row
        # Review edits replace the eligible reply at its original turn, including
        # its use as history for subsequent targets in this chunk.
        for turn, row in targets.items():
            messages[turn]['content'] = row['target']
        if any(m['role'] not in ('user', 'assistant') or not isinstance(m['content'], str)
               or not m['content'].strip() for m in messages):
            raise ValueError('Multi-turn conversation contains an invalid message.')
        if any(messages[i]['role'] == messages[i - 1]['role'] for i in range(1, len(messages))):
            raise ValueError('Prepared multi-turn conversation must alternate speakers.')
        yield conversation_id, system, messages, targets


def build_multiturn_training(tokenizer, records, config):
    """Return pretokenized chunks, a target-selection report, and per-target audit.

    The sample cap counts eligible clinician replies, not chunks. Unselected,
    filtered and review-rejected replies may remain context but never get labels.
    Each selected target occurs in the loss exactly once. Training reserves space
    for complete supplied replies; generation allowances apply only to evaluation.
    """
    if tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer is missing its end-of-message token.')
    limit = config['max_context_tokens']
    conversations, available, audit = [], [], []
    with Progress('Building multi-turn conversation tokens') as progress:
        for conversation_id, system, messages, targets in _conversations(records):
            all_text = [system['content']] + [m['content'] for m in messages]
            if any(marker in value.casefold() for value in all_text
                   for marker in ('<|im_start|>', '<|im_end|>', '<|endoftext|>')):
                raise ValueError('Reserved model control token in multi-turn conversation.')
            system_ids = _render(tokenizer, [system])
            if len(system_ids) >= limit:
                raise ValueError('System prompt alone exhausts the training context budget.')
            atoms = []
            index = 0
            while index < len(messages):
                # An initial clinician greeting is history, never a target.
                end = index + (2 if messages[index]['role'] == 'user' else 1)
                atom_messages = messages[index:end]
                if atom_messages[-1]['role'] != 'assistant':
                    raise ValueError('Prepared conversation must end at a clinician target.')
                full = _render(tokenizer, [system] + atom_messages)
                prompt = _render(tokenizer, [system] + atom_messages[:-1], generation=True)
                if full[:len(system_ids)] != system_ids or full[:len(prompt)] != prompt:
                    raise ValueError('Chat-template prefix mismatch in multi-turn encoding.')
                suffix = full[len(prompt):]
                if tokenizer.eos_token_id not in suffix:
                    raise ValueError('Clinician reply is missing its end-of-message token.')
                ids = full[len(system_ids):]
                start = len(prompt) - len(system_ids)
                stop = start + suffix.index(tokenizer.eos_token_id) + 1
                row = targets.get(end - 1)
                fits = len(full) <= limit
                if row is not None:
                    entry = {'id': row['id'], 'conversation_id': conversation_id,
                             'turn_index': end - 1, 'exchange_tokens': len(ids),
                             'target_tokens': stop - start}
                    if fits:
                        available.append(row)
                    else:
                        entry['reason'] = 'latest_turn_and_target_too_long'
                    audit.append(entry)
                atoms.append({'messages': atom_messages, 'ids': ids, 'start': start,
                              'stop': stop, 'row': row, 'fits': fits})
                index = end
            conversations.append((conversation_id, system, system_ids, atoms))
            progress.update(len(conversations), f'{len(available):,} eligible replies')
    if not available:
        raise NoFittingExamples(audit)
    # Stable order independent of incoming prepared-file row order.
    available.sort(key=lambda row: row['id'])
    cap = config['max_train_samples']
    selected = available
    if cap is not None and cap < len(available):
        indices = sorted(random.Random(config['seed']).sample(range(len(available)), cap))
        selected = [available[i] for i in indices]
    selected_ids = {row['id'] for row in selected}
    for entry in audit:
        entry['selected'] = entry['id'] in selected_ids
        if 'reason' not in entry and not entry['selected']:
            entry['reason'] = 'training_sample_limit'

    batches, chunks = [], []
    with Progress('Assembling bounded multi-turn chunks', len(conversations)) as progress:
        for number, (conversation_id, system, system_ids, atoms) in enumerate(conversations, 1):
            pending, token_count = [], len(system_ids)

            def flush():
                if not pending:
                    return
                ids, labels, messages, target_ids = list(system_ids), [-100] * len(system_ids), [system], []
                for atom in pending:
                    ids.extend(atom['ids'])
                    atom_labels = [-100] * len(atom['ids'])
                    row = atom['row']
                    if row is not None and row['id'] in selected_ids:
                        atom_labels[atom['start']:atom['stop']] = atom['ids'][atom['start']:atom['stop']]
                        target_ids.append(row['id'])
                    labels.extend(atom_labels)
                    messages.extend(atom['messages'])
                if not target_ids:
                    return
                # Refuse context-sensitive templates rather than silently train
                # on concatenations that differ from real conversational input.
                if _render(tokenizer, messages) != ids:
                    raise ValueError('Chat template is not composable across whole exchanges; '
                                     'multi-turn tokenization cannot safely use this template.')
                if len(ids) > limit:
                    raise ValueError('Multi-turn chunk exceeds its token budget.')
                masks = [int(label != -100) for label in labels]
                batches.append({'input_ids': ids, 'attention_mask': [1] * len(ids),
                                'labels': labels, 'assistant_masks': masks,
                                'messages': [dict(m) for m in messages]})
                chunks.append({'conversation_id': conversation_id, 'example_ids': target_ids,
                               'input_tokens': len(ids), 'supervised_tokens': sum(masks)})

            for atom in atoms:
                if not atom['fits']:
                    flush()
                    pending, token_count = [], len(system_ids)
                    continue
                if token_count + len(atom['ids']) > limit:
                    flush()
                    pending, token_count = [], len(system_ids)
                pending.append(atom)
                token_count += len(atom['ids'])
            flush()
            progress.update(number, f'{len(batches):,} chunks')
    supervised_ids = [identity for chunk in chunks for identity in chunk['example_ids']]
    if len(supervised_ids) != len(selected_ids) or set(supervised_ids) != selected_ids:
        raise ValueError('Multi-turn target accounting mismatch; refusing incomplete or repeated supervision.')
    report = {'mode': 'assistant_only', 'requested_limit': cap, 'available_examples': len(available),
              'selected_examples': len(selected), 'seed': config['seed'],
              'example_ids': [row['id'] for row in selected],
              'patient_groups': len({row['group_id'] for row in selected}),
              'training_chunks': len(batches), 'chunks': chunks,
              'input_tokens': sum(c['input_tokens'] for c in chunks),
              'supervised_tokens': sum(c['supervised_tokens'] for c in chunks),
              'exclusion_counts': dict(Counter(a['reason'] for a in audit if 'reason' in a)),
              'context_policy': 'nonoverlapping_whole_exchanges',
              'note': 'Sample counts refer to clinician targets, not chunks. Each chunk repeats '
                      'the system prompt and uses local context only; no history overlaps chunks. '
                      'Oversized exchanges are excluded whole. Evaluation context policy is unchanged.'}
    return batches, report, audit
