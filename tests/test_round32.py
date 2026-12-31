import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from cross_task.gpu import score
from cross_task.common import *


def test_masks():
    m = masks(32)
    assert (m.sum(0) == 64).all() and (m.sum(1) == 16).all()


def test_fixed():
    for n in ["sst", "ag", "qa", "bank"]:
        m = read(dirs[32] / (n + "_manifest.json"))
        assert len(set(sum(m["groups"], []))) == 192 and len(m["groups"]) == 48


def test_split():
    assert unique(["abc", " B", "abc", "b"], {"b"}) == [0]


def test_batch():
    torch.manual_seed(42)
    net = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=30,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    for answers in [[[3], [4]], [[3, 4], [5], [7, 6, 9]]]:
        ps = [[1, 2], [1, 2, 3, 4, 5]]
        v = score(net, ps, answers, 0)
        for i, p in enumerate(ps):
            np.testing.assert_allclose(v[i], score(net, [p], answers, 0)[0], atol=1e-5)
            for j, a in enumerate(answers):
                seq = torch.tensor([p + a])
                lab = seq.clone()
                lab[:, : len(p)] = -100
                assert abs(v[i, j] + net(seq, labels=lab).loss.item()) < 1e-5


def test_dimensions():
    for k in [2, 4, 5, 10, 100]:
        assert np.eye(k)[np.arange(128) % k].shape == (128, k)
