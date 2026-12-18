"""Forward-only tests. No data downloads, training or parameter updates."""
import tempfile
import unittest
from pathlib import Path
from collections import Counter

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from torch.utils.tensorboard import SummaryWriter

from config import SPECIAL, get_config
from dataset import BilingualDataset, Buckets, Collate
from evaluate import metrics
from model import MultiHeadAttentionBlock
from plot_metrics import plots
from preprocess import filter_pairs, encode_cache, clean
from train import configure, validate, lr_factor, save, restore
from utils import make_model, atomic_save, load_model, read_state, generate


def tokenizer(reverse=False):
    specials = SPECIAL[::-1] if reverse else SPECIAL
    vocab = {s: i for i, s in enumerate(specials+sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab, [], unk_token="[UNK]"))
    tok.add_special_tokens(specials)
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


class Tests(unittest.TestCase):
    def setUp(self):
        self.toks = tokenizer(), tokenizer(True)
        self.cfg = dict(get_config(), d_model=16, h=2, N=1, d_ff=32, batch_size=2, amp=False)
        self.pairs = [([8, 7, 6], [8, 9]), ([6], [7])]
        self.cpu = torch.device("cpu")
        torch.set_num_threads(2)

    def test_cache(self):
        texts = [("hello", "नमस्ते"), ("hello", "नमस्ते"), ("test", "भारत"),
                 ("", "है"), ("a"*140, "भारत"), ("help", "मदद")]
        rows = [{"translation": dict(en=a, hi=b)} for a, b in texts]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"pairs"
            counts = filter_pairs(rows, {"test"}, path)
            encode_cache(path, root, self.toks, counts)
            self.assertEqual(counts, Counter(kept=2, duplicate=1, overlap=1, empty=1, too_long=1))
            ds = BilingualDataset(root)
            self.assertEqual(self.toks[1].decode(ds[0][1]), clean("नमस्ते"))
            self.cfg.update(batch_size=1)
            order = list(Buckets(ds, self.cfg, 2))
            self.assertEqual(list(Buckets(ds, self.cfg, 2, 1)), order[1:])
            self.assertEqual(sorted(sum(order, [])), [0, 1])
            del ds

    @torch.inference_mode()
    def test_attention_and_loss(self):
        collate = Collate(self.toks)
        src, dec, sm, dm, labels = collate(self.pairs)
        self.assertEqual(src[1].tolist(), [2, 6, 3, 1, 1])
        self.assertEqual(dec[0].tolist(), [1, 8, 9])
        self.assertEqual(labels[1].tolist(), [7, 0, 2])
        self.assertFalse(sm[1, 0, 0, 3])
        self.assertFalse(dm[0, 0, 0, 1])
        model = make_model(self.cfg, self.toks, self.cpu).eval()
        def forward():
            return model.decode(model.encode(src, sm), sm, dec, dm)
        expected = forward()
        for block in model.modules():
            if isinstance(block, MultiHeadAttentionBlock):
                block.manual_attention = True
        torch.testing.assert_close(expected, forward())
        dec[0, 2] = 13
        torch.testing.assert_close(expected[:, :2], forward()[:, :2])
        a = validate(model, self.pairs, collate, self.cpu, self.cfg)
        b = validate(model, self.pairs, collate, self.cpu, dict(self.cfg, batch_size=1))
        self.assertAlmostEqual(a, b, places=5)

    @torch.inference_mode()
    def test_checkpoint_inference(self):
        model = make_model(self.cfg, self.toks, self.cpu).eval()
        model.projection_layer.proj.bias[0] = 100
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.pt"
            atomic_save(path, dict(model=model.state_dict(), config=self.cfg, fingerprint="abc"))
            restored = load_model(path, {"fingerprint": "abc"}, self.toks, self.cpu)
            with self.assertRaises(ValueError):
                read_state(path, {"fingerprint": "xyz"})
            for beam in (1, 4):
                self.assertEqual(generate(restored, [[8], [9, 8]], self.toks, self.cpu, beam), ["", ""])

    def test_resume_without_updates(self):
        model = make_model(self.cfg, self.toks, self.cpu)
        opt = torch.optim.AdamW(model.parameters())
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, 3))
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        meta = {"fingerprint": "test"}
        objects = (model, opt, schedule, scaler)
        progress = restore(None, *objects, self.cpu)
        progress.update(batch=5, interval_tokens=27, interval_loss=90.)
        with tempfile.TemporaryDirectory() as tmp:
            save(Path(tmp), ["latest"], *objects, self.cfg, meta, progress, self.cpu)
            expected = torch.rand(3)
            state = read_state(Path(tmp)/"latest.pt", meta)
            self.assertEqual(restore(state, *objects, self.cpu), progress)
            torch.testing.assert_close(torch.rand(3), expected)

    def test_logging(self):
        sentence = ["यह एक अच्छी बात है"]
        scores = metrics(sentence, sentence)
        self.assertAlmostEqual(scores["bleu"], 100)
        self.assertAlmostEqual(scores["chrf"], 100)
        with tempfile.TemporaryDirectory() as tmp:
            with SummaryWriter(tmp) as writer:
                writer.add_scalar("loss/train_loss", 1., 1)
            plots([dict(step=1, train_loss=1., val_loss=2., **scores)], Path(tmp))
            self.assertTrue((Path(tmp)/"training_dashboard.png").exists())
        self.assertEqual(lr_factor(1999, 2000), 1)
        with self.assertRaises(ValueError):
            configure(None, {"grad_accumulation": 0})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.inference_mode()
    def test_amp_forward(self):
        device = torch.device("cuda")
        cfg = get_config()
        model = make_model(cfg, self.toks, device).eval()
        for manual in (False, True):
            for block in model.modules():
                if isinstance(block, MultiHeadAttentionBlock):
                    block.manual_attention = manual
            self.assertGreater(validate(model, self.pairs, Collate(self.toks), device, cfg), 0)
