import os
import torch

from model import HDCLanguageModel
from tokenizer import CharTokenizer
from utils import count_parameters, save_checkpoint, load_checkpoint


def tiny_model(vocab=16, dim=32, ctx=16):
    return HDCLanguageModel(vocab_size=vocab, dimension=dim, context_length=ctx,
                            num_layers=1, memory_size=64)


def test_tokenizer_roundtrip_and_save_load(tmp_path):
    tok = CharTokenizer.train("hello world, hello hdc!")
    ids = tok.encode("hello hdc!")
    assert tok.decode(ids) == "hello hdc!"
    # unknown chars map to UNK, never crash
    assert tok.encode("héllo 🚀")
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = CharTokenizer.load(p)
    assert tok2.decode(ids) == "hello hdc!"
    assert tok2.vocab_size == tok.vocab_size


def test_model_forward_dims():
    m = tiny_model()
    x = torch.randint(0, 16, (2, 16))
    logits = m(x)
    assert logits.shape == (2, 16, 16)


def test_causal_no_future_leakage():
    torch.manual_seed(0)
    m = tiny_model()
    m.eval()
    x = torch.randint(0, 16, (1, 16))
    with torch.no_grad():
        base = m(x)[:, -1, :]
    # perturb only the LAST token: earlier logits must be bit-identical
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 16
    with torch.no_grad():
        early_before = m(x)[:, :-1, :]
        early_after = m(x2)[:, :-1, :]
    assert torch.equal(early_before, early_after), "future token leaked into past logits"


def test_loss_and_backward():
    m = tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 16, (2, 16))
    loss = HDCLanguageModel.causal_loss(m(x), x)
    assert torch.isfinite(loss) and loss.item() > 0
    opt.zero_grad()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    opt.step()


def test_checkpoint_save_load(tmp_path):
    m = tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 16, (2, 16))
    before = m(x).detach()
    p = str(tmp_path / "ckpt.pt")
    save_checkpoint(p, m, opt, 7, {"note": "test"}, None)
    assert os.path.exists(p)
    m2 = tiny_model()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    ckpt = load_checkpoint(p, m2, opt2)
    assert ckpt["step"] == 7
    assert torch.allclose(m2(x), before)


def test_param_count_positive():
    total, trainable = count_parameters(tiny_model())
    assert total > 0 and trainable == total
