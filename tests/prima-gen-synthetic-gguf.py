#!/usr/bin/env python3
"""Generate tiny synthetic GGUF models for validating prima.cpp arch support.

Usage: python3 prima-gen-synthetic-gguf.py <arch> <out.gguf>
Supported archs: qwen3moe, qwen3, qwen2, qwen2moe, qwen

Uses only numpy + the repo's gguf-py (torch-free). Weights are small random
values; tokenizer is a byte-level BPE (256 byte tokens, no merges) with the
"qwen2" pre-tokenizer. Purpose: run the same GGUF on the fork and on a
reference llama.cpp build (e.g. /usr/bin/llama-cli) and compare outputs at
temp 0 - matching tokens mean the graph/loaders are correct.
"""
import sys
import types

# gguf-py imports sentencepiece at module level (only needed for SPM vocab);
# stub it out before import.
spm = types.ModuleType('sentencepiece')
spm.SentencePieceProcessor = object
sys.modules.setdefault('sentencepiece', spm)

sys.path.insert(0, '/home/evm/Downloads/prima.cpp/prima.cpp/gguf-py')

import numpy as np
import gguf


# --- gpt2 byte-level token strings (same mapping as llama.cpp unicode.cpp) ---
def byte_tokens():
    """byte-level BPE vocabulary: 256 single-byte tokens, no merges."""
    tokens = []
    for ch in range(0x21, 0x7E + 1):
        tokens.append(chr(ch))
    for ch in range(0xA1, 0xAC + 1):
        tokens.append(chr(ch))
    for ch in range(0xAE, 0xFF + 1):
        tokens.append(chr(ch))
    n = 0
    for ch in range(256):
        if ch < 0x21 or (0x7E < ch < 0xA1) or ch == 0xAD:
            tokens.append(chr(256 + n))
            n += 1
    assert len(tokens) == 256
    return tokens


def rnd(shape, scale=0.02):
    """deterministic small random float32 tensor (fixed seed 42), the weights of the synthetic models."""
    return (np.random.default_rng(42).standard_normal(shape) * scale).astype(np.float32)


def write_model(out, arch, h, tensors, embd_f16=False, pre='qwen2'):
    """writes one GGUF file: hyperparameters h, the tokenizer and the tensors."""
    w = gguf.GGUFWriter(out, arch)
    w.add_name(f'synthetic-{arch}')
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)

    w.add_context_length(512)
    w.add_embedding_length(h['n_embd'])
    w.add_block_count(h['n_layer'])
    w.add_head_count(h['n_head'])
    w.add_head_count_kv(h['n_head_kv'])
    w.add_key_length(h['head_dim'])
    w.add_value_length(h['head_dim'])
    w.add_feed_forward_length(h.get('n_ff', 64))
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(h['head_dim'])
    w.add_layer_norm_rms_eps(1e-6)
    if h.get('n_expert'):
        w.add_expert_count(h['n_expert'])
        w.add_expert_used_count(h['n_expert_used'])
        w.add_expert_feed_forward_length(h['n_ff_exp'])
    if h.get('n_ff_shexp'):
        w.add_expert_shared_feed_forward_length(h['n_ff_shexp'])

    # tokenizer: byte-level BPE, no merges, qwen2 pre-tokenizer
    toks = byte_tokens() + ['<|im_end|>', '<|endoftext|>']
    types_ = [gguf.TokenType.NORMAL] * 256 + [gguf.TokenType.CONTROL] * 2
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre(pre)
    w.add_token_list(toks)
    w.add_token_types(types_)
    w.add_token_merges([chr(256) + ' ' + chr(256)])  # dummy merge, unreachable in ASCII prompts
    w.add_eos_token_id(257)   # <|im_end|>

    for name, arr in tensors:
        a = np.ascontiguousarray(arr)
        is_elementwise = name.endswith('norm.weight') or name.endswith('.bias')
        keep_f32 = is_elementwise or (not embd_f16 and (name.startswith('token_embd') or name == 'output.weight'))
        if not keep_f32:
            a = a.astype(np.float16)  # non-embedding tensors are F16 by default
        w.add_tensor(name, a)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f'wrote {out}: {len(tensors)} tensors, n_vocab={len(toks)}')


def gen_qwen3moe(out, embd_f16=False, n_layer=2):
    """synthetic qwen3moe model (MoE FFN, n_layer blocks)."""
    h = dict(n_layer=n_layer, n_embd=64, n_head=8, n_head_kv=2, head_dim=8,
             n_expert=4, n_expert_used=2, n_ff_exp=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.attn_k_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate_inp.weight', rnd((h['n_expert'], E))),
            (f'blk.{i}.ffn_gate_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
            (f'blk.{i}.ffn_down_exps.weight', rnd((h['n_expert'], E, h['n_ff_exp']))),
            (f'blk.{i}.ffn_up_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
        ]
    write_model(out, 'qwen3moe', h, t, embd_f16)


def gen_qwen3(out, embd_f16=False, n_layer=2):
    """synthetic qwen3 dense model (QK-norm, n_layer blocks)."""
    h = dict(n_layer=n_layer, n_embd=64, n_head=8, n_head_kv=2, head_dim=8, n_ff=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.attn_k_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
        ]
    write_model(out, 'qwen3', h, t, embd_f16)


def gen_qwen2_common(out, arch, moe, embd_f16=False, n_layer=2):
    """shared generator for qwen2 and qwen2moe (moe selects the expert FFN)."""
    h = dict(n_layer=2, n_embd=64, n_head=8, n_head_kv=2, head_dim=8, n_ff=64)
    if moe:
        h.update(n_expert=4, n_expert_used=2, n_ff_exp=64, n_ff_shexp=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q.bias', rnd((h['n_head'] * D,), 0.1)),
            (f'blk.{i}.attn_k.bias', rnd((HKV * D,), 0.1)),
            (f'blk.{i}.attn_v.bias', rnd((HKV * D,), 0.1)),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
        ]
        if moe:
            t += [
                (f'blk.{i}.ffn_gate_inp.weight', rnd((h['n_expert'], E))),
                (f'blk.{i}.ffn_gate_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
                (f'blk.{i}.ffn_down_exps.weight', rnd((h['n_expert'], E, h['n_ff_exp']))),
                (f'blk.{i}.ffn_up_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
                (f'blk.{i}.ffn_gate_inp_shexp.weight', rnd((E,))),
                (f'blk.{i}.ffn_gate_shexp.weight', rnd((h['n_ff_shexp'], E))),
                (f'blk.{i}.ffn_up_shexp.weight', rnd((h['n_ff_shexp'], E))),
                (f'blk.{i}.ffn_down_shexp.weight', rnd((E, h['n_ff_shexp']))),
            ]
        else:
            t += [
                (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
                (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
                (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
            ]
    write_model(out, arch, h, t, embd_f16)


def gen_llama(out, embd_f16=False, n_layer=2):
    """synthetic llama dense model (separate q/k/v without biases)."""
    # plain llama-3 style dense block: separate q/k/v without biases
    h = dict(n_layer=n_layer, n_embd=64, n_head=8, n_head_kv=2, head_dim=8, n_ff=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
        ]
    write_model(out, 'llama', h, t, embd_f16, pre='llama-bpe')


def gen_qwen(out, embd_f16=False, n_layer=2):
    """synthetic qwen v1 model (multi-head attention, fused qkv)."""
    # Qwen v1 is multi-head (MHA): K/V are n_embd wide, matching the fused qkv
    h = dict(n_layer=n_layer, n_embd=64, n_head=8, n_head_kv=8, head_dim=8, n_ff=64)
    E, D = h['n_embd'], h['head_dim']
    n_ff_half = h['n_ff'] // 2  # qwen v1 loader uses n_ff/2 shapes
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_qkv.weight', rnd((3 * E, E))),
            (f'blk.{i}.attn_qkv.bias', rnd((3 * E,), 0.1)),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((n_ff_half, E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, n_ff_half))),
            (f'blk.{i}.ffn_up.weight', rnd((n_ff_half, E))),
        ]
    write_model(out, 'qwen', h, t, embd_f16)


def gen_rwkv6qwen2(out, embd_f16=False, n_layer=2):
    """synthetic rwkv6qwen2 model (gated linear attention variant)."""
    # RWKV6-Qwen2 (qrwkv/gated-linear-attn variant: no time_mix_first, no ln,
    # fused lerp, token_shift_count=1). Reference: upstream rwkv6qwen2.cpp.
    E = 64
    h = dict(n_layer=n_layer, n_embd=E, n_head=2, n_head_kv=2, head_size=32,
             n_ff=64, tme=16, tde=8, head_dim=8)
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.time_mix_w1.weight', rnd((h['tme'] * 5, E))),
            (f'blk.{i}.time_mix_w2.weight', rnd((5, E, h['tme']))),
            (f'blk.{i}.time_mix_lerp_x.weight', rnd((E,), 0.1)),
            (f'blk.{i}.time_mix_lerp_fused.weight', rnd((5, 1, 1, E), 0.1)),
            (f'blk.{i}.time_mix_decay.weight', rnd((E,), 0.1)),
            (f'blk.{i}.time_mix_decay_w1.weight', rnd((h['tde'], E))),
            (f'blk.{i}.time_mix_decay_w2.weight', rnd((E, h['tde']))),
            (f'blk.{i}.time_mix_key.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_value.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_receptance.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_gate.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_output.weight', rnd((E, E))),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
        ]
    w = gguf.GGUFWriter(out, 'rwkv6qwen2')
    w.add_name('synthetic-rwkv6qwen2')
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    w.add_context_length(512)
    w.add_embedding_length(E)
    w.add_block_count(h['n_layer'])
    w.add_head_count(h['n_head'])
    w.add_head_count_kv(h['n_head_kv'])
    w.add_feed_forward_length(h['n_ff'])
    w.add_wkv_head_size(h['head_size'])
    w.add_time_mix_extra_dim(h['tme'])
    w.add_time_decay_extra_dim(h['tde'])
    w.add_rescale_every_n_layers(0)
    w.add_key_value('rwkv6qwen2.token_shift_count', 1, gguf.GGUFValueType.UINT32)
    w.add_layer_norm_rms_eps(1e-6)
    toks = byte_tokens() + ['<|im_end|>', '<|endoftext|>']
    types_ = [gguf.TokenType.NORMAL] * 256 + [gguf.TokenType.CONTROL] * 2
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre('qwen2')
    w.add_token_list(toks)
    w.add_token_types(types_)
    w.add_token_merges([chr(256) + ' ' + chr(256)])
    w.add_eos_token_id(257)
    for name, arr in t:
        a = np.ascontiguousarray(arr)
        keep_f32 = a.ndim == 1 or name.endswith('norm.weight') or name.endswith('lerp_fused.weight') or (not embd_f16 and (name.startswith('token_embd') or name == 'output.weight'))
        if not keep_f32:
            a = a.astype(np.float16)
        w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f'wrote {out}: {len(t)} tensors')


def main():
    """command line entry: prima-gen-synthetic-gguf.py <arch> <out.gguf> [options]; writes the model."""
    arch, out = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    embd_f16 = '--f16-embd' in args
    n_layer = 2
    if '--n-layer' in args:
        n_layer = int(args[args.index('--n-layer') + 1])
    if arch == 'qwen3moe':
        gen_qwen3moe(out, embd_f16, n_layer)
    elif arch == 'qwen3':
        gen_qwen3(out, embd_f16, n_layer)
    elif arch == 'qwen2':
        gen_qwen2_common(out, 'qwen2', moe=False, embd_f16=embd_f16, n_layer=n_layer)
    elif arch == 'qwen2moe':
        gen_qwen2_common(out, 'qwen2moe', moe=True, embd_f16=embd_f16, n_layer=n_layer)
    elif arch == 'qwen':
        gen_qwen(out, embd_f16, n_layer)
    elif arch == 'llama':
        gen_llama(out, embd_f16, n_layer)
    elif arch == 'rwkv6qwen2':
        gen_rwkv6qwen2(out, embd_f16, n_layer)
    else:
        raise SystemExit(f'unsupported arch: {arch}')


if __name__ == '__main__':
    main()

