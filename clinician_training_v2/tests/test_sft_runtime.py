"""Optional real TRL CPU integration; no model downloads or CUDA required."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                        ('torch', 'transformers', 'peft', 'accelerate', 'trl', 'datasets')),
                     'Optional TRL training dependencies are not installed')
class SFTRuntimeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RUN_QWEN_TOKENIZER_TEST') == '1',
                         'Set RUN_QWEN_TOKENIZER_TEST=1 after caching the pinned Qwen tokenizer')
    def test_production_tokenizer_chunks_use_real_sft_without_retemplating(self):
        import torch
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        from trl import SFTConfig
        from clinician_training_v2.data import prepare_records
        from clinician_training_v2.multiturn import build_multiturn_training
        from clinician_training_v2.runtime import add_adapter, make_trainer
        from clinician_training_v2.settings import load_config
        from clinician_training_v2.tokenization import encode_split

        torch.set_num_threads(1)
        config = load_config()
        config.update(assistant_only_loss=True, epochs=1, gradient_accumulation_steps=1,
                      max_context_tokens=256, max_new_tokens=4, validation_checks_per_epoch=1)
        tokenizer = AutoTokenizer.from_pretrained(config['model_id'], revision=config['model_revision'],
                                                  local_files_only=True)
        prepared = prepare_records(Path(__file__).resolve().parents[2] / 'sample_conversations', config)
        chunks, report, _ = build_multiturn_training(tokenizer, prepared['train'], config)
        self.assertGreater(report['selected_examples'], len(chunks))
        for chunk in chunks:
            self.assertEqual(chunk['input_ids'], tokenizer.apply_chat_template(
                chunk['messages'], tokenize=True, return_dict=False, add_generation_prompt=False))
            self.assertLessEqual(len(chunk['input_ids']), config['max_context_tokens'])
            self.assertGreater(sum(token == tokenizer.eos_token_id for token in chunk['labels']), 1)
        validation, _, _ = encode_split(tokenizer, prepared['validation'][:1], config)
        tiny = Qwen3Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
                          num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                          head_dim=8, max_position_embeddings=256,
                          eos_token_id=[151643, 151645], pad_token_id=tokenizer.pad_token_id)
        model = add_adapter(Qwen3ForCausalLM(tiny), config)
        original_template = tokenizer.chat_template
        original_prompt = tokenizer.apply_chat_template(prepared['validation'][0]['messages'],
                                                       tokenize=True, add_generation_prompt=True)
        def cpu_arguments(**kwargs):
            kwargs.update(bf16=False, fp16=False, use_cpu=True, dataloader_pin_memory=False,
                          disable_tqdm=True)
            return SFTConfig(**kwargs)
        with tempfile.TemporaryDirectory() as directory, patch('trl.SFTConfig', side_effect=cpu_arguments):
            trainer = make_trainer(model, tokenizer, config, chunks, validation, Path(directory))
            trainer.train()
            self.assertTrue(trainer.state.best_model_checkpoint)
            self.assertEqual(tokenizer.chat_template, original_template)
            self.assertEqual(tokenizer.apply_chat_template(prepared['validation'][0]['messages'],
                             tokenize=True, add_generation_prompt=True), original_prompt)
            self.assertEqual(model.generation_config.eos_token_id, [151643, 151645])
            self.assertEqual(trainer.train_dataset[0]['labels'], chunks[0]['labels'])

    def test_multi_turn_masks_survive_training_validation_and_adapter_reload(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from trl import SFTConfig, SFTTrainer
        from peft import PeftModel
        from clinician_training_v2.runtime import add_adapter, make_trainer
        from clinician_training_v2.settings import load_config

        torch.set_num_threads(1)
        config = load_config()
        config.update(assistant_only_loss=True, epochs=1, gradient_accumulation_steps=1,
                      train_batch_size=2, max_context_tokens=64, max_new_tokens=4,
                      validation_checks_per_epoch=1)
        backend = Tokenizer(WordLevel({
            '[PAD]': 0, '[UNK]': 1, '[EOS]': 2, 'system': 3, 'user': 4, 'assistant': 5,
            'help': 6, 'breakfast': 7, 'why': 8, 'busy': 9, 'plan': 10, 'okay': 11,
        }, unk_token='[UNK]'))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]',
                                           unk_token='[UNK]', eos_token='[EOS]')
        tokenizer.chat_template = (
            "{% for message in messages %}{{ message['role'] + ' ' }}"
            "{% if message['role'] == 'assistant' %}{% generation %}"
            "{{ message['content'] + ' [EOS]' }}{% endgeneration %}{{ ' ' }}"
            "{% else %}{{ message['content'] + ' [EOS] ' }}{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}"
        )
        messages = [
            {'role': 'system', 'content': 'help'},
            {'role': 'user', 'content': 'breakfast'},
            {'role': 'assistant', 'content': 'why'},
            {'role': 'user', 'content': 'busy'},
            {'role': 'assistant', 'content': 'plan'},
            {'role': 'user', 'content': 'okay'},
            {'role': 'assistant', 'content': 'help'},
        ]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                 return_assistant_tokens_mask=True)
        mask = encoded['assistant_masks']
        # Simulate a filtered first assistant turn: it stays context, never a target.
        first_start = mask.index(1)
        mask[first_start:first_start + 2] = [0, 0]
        row = dict(input_ids=encoded['input_ids'], attention_mask=encoded['attention_mask'],
                   assistant_masks=mask, labels=[token if selected else -100
                                                 for token, selected in zip(encoded['input_ids'], mask)],
                   messages=messages)
        short = {key: value[:first_start + 2] for key, value in row.items() if key != 'messages'}
        short['messages'] = messages[:3]
        short['assistant_masks'] = [0] * first_start + [1, 1]
        short['labels'] = [-100] * first_start + short['input_ids'][-2:]
        validation = [{key: value for key, value in short.items()
                       if key in ('input_ids', 'attention_mask', 'labels')}]
        tiny_config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                  head_dim=8, max_position_embeddings=64,
                                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        model = add_adapter(Qwen3ForCausalLM(tiny_config), config)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

        def cpu_arguments(**kwargs):
            kwargs.update(bf16=False, fp16=False, use_cpu=True, dataloader_pin_memory=False,
                          disable_tqdm=True)
            return SFTConfig(**kwargs)

        with tempfile.TemporaryDirectory() as directory, patch('trl.SFTConfig', side_effect=cpu_arguments):
            trainer = make_trainer(model, tokenizer, config, [row, short] * 2, validation,
                                   Path(directory) / 'checkpoints')
            self.assertIsInstance(trainer, SFTTrainer)
            self.assertTrue(trainer.args.assistant_only_loss)
            self.assertIsNone(trainer.args.max_length)
            self.assertEqual(trainer.train_dataset[0]['input_ids'], row['input_ids'])
            self.assertEqual(trainer.train_dataset[0]['labels'], row['labels'])
            batch = trainer.data_collator([trainer.train_dataset[0], trainer.train_dataset[1]])
            self.assertEqual(batch['labels'][0].tolist(), row['labels'])
            self.assertTrue(torch.all(batch['labels'][1, len(short['labels']):] == -100))
            self.assertEqual(sum(token == tokenizer.eos_token_id for token in row['labels']), 2)
            eval_batch = next(iter(trainer.get_eval_dataloader()))
            self.assertEqual(eval_batch['labels'][0].tolist(), validation[0]['labels'])
            trainer.train()
            self.assertGreater(trainer.state.global_step, 0)
            self.assertTrue(trainer.state.best_model_checkpoint)
            self.assertTrue(any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before))
            self.assertTrue(torch.isfinite(torch.tensor(trainer.evaluate()['eval_loss'])))
            from clinician_training_v2.evaluation import target_loss, evaluate_generation
            score = target_loss(trainer.model, validation)
            self.assertTrue(torch.isfinite(torch.tensor(score['target_nll'])))
            replies, _ = evaluate_generation(trainer.model, tokenizer,
                [{'id': 'probe', 'messages': messages[:2], 'target': 'why'}],
                {**config, 'eval_examples': 1, 'eval_seeds': [17], 'max_new_tokens': 2})
            self.assertEqual(len(replies), 1)
            trainer.model.save_pretrained(Path(directory) / 'adapter')
            restored = PeftModel.from_pretrained(Qwen3ForCausalLM(tiny_config), Path(directory) / 'adapter')
            self.assertTrue(restored.peft_config['default'].use_rslora)
