"""05:30 day encoder for Jeju delays and cancellations.

Design: Code/model/transformer/제주공항 0530 딥러닝 아키텍처 상세 설계도 (인코더·FFN 보강판, 논문 문체).html. One sample is one
service day: every timetable flight, ordered by planned minute (arrivals first, then flight number). Per flight:
airline, counterpart airport and flight number embeddings, the 30 confirmed operation values (49 with the 19
proposed ones under --with-proposed, a separate model) and 26 weather values (Data/model/dl_inputs.csv.gz). Weather modulates the operation vector (FiLM), a 16-dim time encoding is added, a [DAY]
token is prepended and a 2-layer Pre-LN encoder with time-gap and same-airline attention biases mixes the day.
Head A gives P(cancel), head B P(delay | operated), head C the day's log(1 + cancellations). Head D (added 2026-12-02,
not in the design) gives the delay in minutes of an operated flight, as log(1 + minutes); early departures count as 0.

--with-warnings adds the 7 day-level weather warning flags (proposed `warn_*`) to the weather input, separately from
--with-proposed so that their contribution can be measured on their own.

Run from the project root (this trains the model):
  python -I Code/model/transformer/day_transformer.py [--split main|rolling|ratio|final] [--epochs 100] [--with-proposed]
      [--with-warnings] [--seed N] [--day-weight W] [--unidirectional] [--no-film] [--no-attn-bias] [--no-day-head] [--no-flight-emb]
Results are versioned. --split final retrains on every day using a --split main result from the same version and flags.
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probability_metrics import EXCLUDED_DAYS, MASKED_SHARE, cancellation_by_day, probability_metrics

ROOT = Path(__file__).resolve().parents[3]
FLIGHTS = ROOT / "Data/flight/dataset.csv"
INPUTS = ROOT / "Data/model/dl_inputs.csv.gz"
OUT = ROOT / "Data/model/results/Transformer/day_transformer"
MODEL_VERSION = "v2"  # Bump when model inputs, training or evaluation change.
ABLATIONS = ("unidirectional", "no_film", "no_attn_bias", "no_day_head", "no_flight_emb")
SPLITS = {"main": [("main", "2023-01-01", "2026-01-01", "2026-11-01", "2026-11-30")],  # train from, valid from,
          # Whole years so every season is in training, validation and test; 2024 has no full year before it to split.
          "rolling": [(str(y), "2023-01-01", f"{y - 1}-01-01", f"{y}-01-01", f"{y}-12-31") for y in (2025, 2026)]}
EMB = {"airline_code": 8, "counterpart_airport_code": 10, "flight_number": 16}
D_OPS, D_WX, D_MODEL, HEADS, FFN, LAYERS, HEAD_HIDDEN, DAY_HIDDEN = 64, 32, 96, 4, 192, 2, 64, 32
DROPOUT, FLIGHT_ID_DROPOUT, PE_FREQS, N_BUCKETS = 0.25, 0.2, 8, 10
# Not in the design (§4.2.3 covers flight numbers only): train the <UNK> rows of airline and airport too, for airlines
# and airports first seen after the training period (rolling folds). A new airline always has new flight numbers.
AIRLINE_ID_DROPOUT, AIRPORT_ID_DROPOUT = 0.05, 0.05
UNK = 1
BATCH_DAYS, STORM_CANCELS, STORM_PER_BATCH = 16, 10, (2, 3)
LR, WEIGHT_DECAY, CLIP, PATIENCE = 1e-3, 1e-2, 1.0, 10
LOSS_WEIGHTS = {"cancel": 5.0, "delay": 1.0, "day": 0.1, "minutes": 0.5}  # minutes: head D, provisional
FOCAL_ALPHA, FOCAL_GAMMA = 0.85, 2.0
ALERTS = {"주의": 0.10, "유력": 0.30}  # design §7.5 starting values, the fallback of pick_alerts
ALERT_TARGETS = {"주의": ("recall", 0.80), "유력": ("precision", 0.50)}  # decided 2026-12-02, design §7.5
BASE_RATE_SHRINK = 10  # base-rate model: group rates shrunk to the overall rate by 10 pseudo flights
PLATT_TOLERANCE = 0.2  # design §7.4: Platt instead of temperature when mean predicted cancel rate is this far off
BOOTSTRAP = 500

PROPOSED = ["kr_holiday", "kr_block_len", "kr_block_day", "kr_days_to_block", "kr_days_from_block",
            "foreign_holiday", "foreign_holiday_missing", "pair_exists", "pair_ground_min", "al_arr_35_90_n",
            "al_arr_35_90_delay28", "pair_arr_delay_28d", "fl_rotation_delay_28d", "route_daily_n",
            "next_alt_gap_min", "next_alt_missing", "gmp_curfew_margin", "gmp_curfew_na", "is_last_of_route"]
WARNINGS = ["warn_wind", "warn_snow", "warn_rain", "warn_severe", "pre_wind", "pre_snow", "pre_rain"]  # 0/1 per day
# Input scaling (design §4.3, §4.4); every other column passes through (0/1, one-hot, sin/cos, POP / 100).
LOG1P = ["ctx_dep_before_30", "ctx_dep_after_30", "ctx_arr_before_30", "ctx_arr_after_30", "ctx_all_before_180",
         "fl_n_28d", "prev_cj_cancel_n", "wx_pcp", "wx_sno", "wx_day_pcp", "wx_day_sno",
         "al_arr_35_90_n", "route_daily_n"]
STANDARDISE = LOG1P + ["plan_minute", "fl_delay_28d", "fl_cancel_28d", "al_delay_28d", "al_cancel_28d", "cj_delay_28d",
                       "cj_cancel_28d", "prev_cj_cancel_rate", "prev_cj_delay_rate", "prev_cj_evening_delay_rate",
                       "wx_wsd", "wx_xwind", "wx_along", "wx_tmp", "wx_reh", "wx_dew_dep", "wx_day_max_wsd",
                       "wx_day_max_xwind", "wx_day_rain_hours", "wx_issue_age_h",
                       "kr_block_len", "kr_block_day", "kr_days_to_block", "kr_days_from_block",
                       "al_arr_35_90_delay28", "fl_rotation_delay_28d"]
# Standardised over the rows where they exist and 0 elsewhere (design §4.3.4: "없으면 0"); value: (flag, flag means present)
CONDITIONAL = {"pair_ground_min": ("pair_exists", True), "pair_arr_delay_28d": ("pair_exists", True),
               "next_alt_gap_min": ("next_alt_missing", False), "gmp_curfew_margin": ("gmp_curfew_na", False)}


def load(with_proposed=False, with_warnings=False, *, flights_path=None, inputs_path=None):
    flights = pd.read_csv(flights_path or FLIGHTS, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                          usecols=["id", "schd_date", "direction", "flight_number", "airline_code",
                                   "counterpart_airport_code", "schd_time", "mask", "status", "delay_min"])
    input_path = inputs_path or INPUTS
    inputs = pd.read_csv(input_path)
    df = flights.merge(inputs, on="id", how="left", validate="one_to_one", indicator=True)
    missing = df.loc[df.pop("_merge").eq("left_only"), "id"]
    if len(missing):
        raise ValueError(f"{len(missing):,} flight IDs missing from {input_path}: {', '.join(missing.head())}")
    hm = df["schd_time"].str.split(":", expand=True).astype(int)
    df["t"] = hm[0] * 60 + hm[1]
    df["labelled"] = df["mask"].eq("False") & df["status"].isin(["on_time", "delayed", "cancelled"])
    df["y_cancel"] = (df["labelled"] & df["status"].eq("cancelled")).astype(int)
    df["y_delay"] = (df["labelled"] & df["status"].eq("delayed")).astype(int)
    minutes = pd.to_numeric(df["delay_min"], errors="coerce")
    # Head D target: operated flights with an actual time (1,101 of 658,289 have none); cancellations have no delay.
    df["has_minutes"] = df["labelled"] & df["status"].isin(["on_time", "delayed"]) & minutes.notna()
    df["minutes"] = np.log1p(minutes.clip(lower=0).fillna(0.0)).astype(np.float32)
    df["arrival_first"] = df["direction"].ne("arrival")  # same minute: arrivals first (design §4.1.1)
    df = df.sort_values(["schd_date", "t", "arrival_first", "flight_number"], kind="stable").reset_index(drop=True)
    ops = [c for c in inputs.columns if c != "id" and not c.startswith("wx_") and c not in WARNINGS
           and (with_proposed or c not in PROPOSED)]
    wx = [c for c in inputs.columns if c.startswith("wx_")] + (WARNINGS if with_warnings else [])
    return df, ops, wx


def scored_days(df):
    masked = (~df["labelled"]).groupby(df["schd_date"]).mean()
    return set(masked.index[masked < MASKED_SHARE]) - EXCLUDED_DAYS


class Prep:
    """Dictionaries and scaling fitted on the training rows only (design §4.2.1, §4.3.1)."""

    def __init__(self, train, ops, wx):
        self.ops, self.wx = ops, wx
        self.vocab = {c: {v: i + 2 for i, v in enumerate(sorted(train[c].unique()))} for c in EMB}
        x = self._log(train[ops + wx])
        cols = [c for c in STANDARDISE if c in x]
        self.mean, self.std = x[cols].mean(), x[cols].std().replace(0, 1)
        self.conditional = {}
        for c, (flag, present) in CONDITIONAL.items():
            if c in x:
                v = x.loc[train[flag].eq(1 if present else 0), c]
                self.conditional[c] = (flag, present, v.mean(), v.std() or 1.0)

    def state(self):
        """Plain values only, so torch.load(weights_only=True) reads the checkpoint."""
        return {"ops": self.ops, "wx": self.wx, "vocab": self.vocab,
                "mean": {k: float(v) for k, v in self.mean.items()}, "std": {k: float(v) for k, v in self.std.items()},
                "conditional": {c: [f, p, float(m), float(sd)] for c, (f, p, m, sd) in self.conditional.items()}}

    @classmethod
    def from_state(cls, state):
        prep = cls.__new__(cls)
        prep.ops, prep.wx, prep.vocab = state["ops"], state["wx"], state["vocab"]
        prep.mean, prep.std = pd.Series(state["mean"], dtype=float), pd.Series(state["std"], dtype=float)
        prep.conditional = {c: tuple(v) for c, v in state["conditional"].items()}
        return prep

    @staticmethod
    def _log(x):
        x = x.astype(float).copy()
        cols = [c for c in LOG1P if c in x]
        x[cols] = np.log1p(x[cols])
        return x

    @property
    def sizes(self):
        return [len(self.vocab[c]) + 2 for c in EMB]  # 0 <PAD>, 1 <UNK>

    def days(self, df):
        x = self._log(df[self.ops + self.wx])
        x[self.mean.index] = (x[self.mean.index] - self.mean) / self.std
        for c, (flag, present, mean, std) in self.conditional.items():
            x[c] = np.where(df[flag].eq(1 if present else 0), (x[c] - mean) / std, 0.0)
        if "wx_missing" in df:  # a forecast gap carries only its flag, not standardised zeros (0 °C, 0 %)
            forecast = [c for c in self.wx if c.startswith("wx_") and c != "wx_missing"]  # warnings stay
            x.loc[df["wx_missing"].eq(1).to_numpy(), forecast] = 0.0
        x = x.fillna(0.0).to_numpy(np.float32)  # missing history rates sit at the training mean
        cat = np.stack([df[c].map(self.vocab[c]).fillna(1).astype(int).to_numpy() for c in EMB], 1)
        n_ops = len(self.ops)
        cols = {k: df[k].to_numpy() for k in ("t", "y_cancel", "y_delay", "labelled", "id", "minutes", "has_minutes")}
        return [{"date": date, "cat": torch.from_numpy(cat[i]), "ops": torch.from_numpy(x[i, :n_ops]),
                 "wx": torch.from_numpy(x[i, n_ops:]), "t": torch.from_numpy(cols["t"][i].astype(np.float32)),
                 "y_cancel": torch.from_numpy(cols["y_cancel"][i]), "y_delay": torch.from_numpy(cols["y_delay"][i]),
                 "labelled": torch.from_numpy(cols["labelled"][i]), "id": cols["id"][i],
                 "minutes": torch.from_numpy(cols["minutes"][i].astype(np.float32)),
                 "has_minutes": torch.from_numpy(cols["has_minutes"][i].astype(bool))}
                for date, i in df.groupby("schd_date", sort=True).indices.items()]


def collate(days):
    n = max(len(d["t"]) for d in days)
    lengths = torch.tensor([len(d["t"]) for d in days])
    pad = lambda key, value: torch.stack([F.pad(d[key], (0, 0, 0, n - len(d[key])) if d[key].dim() == 2
                                                else (0, n - len(d[key])), value=value) for d in days])
    batch = {"cat": pad("cat", 0), "ops": pad("ops", 0.0), "wx": pad("wx", 0.0), "t": pad("t", 0.0),
             "y_cancel": pad("y_cancel", 0), "y_delay": pad("y_delay", 0), "minutes": pad("minutes", 0.0)}
    if "recent" in days[0]:
        batch["recent"] = pad("recent", 0.0)
    batch["has_minutes"] = torch.stack([F.pad(d["has_minutes"].to(torch.uint8), (0, n - len(d["t"]))) for d in days]).bool()
    batch["pad_mask"] = torch.arange(n)[None, :] >= lengths[:, None]
    labelled = torch.stack([F.pad(d["labelled"].to(torch.uint8), (0, n - len(d["t"]))) for d in days]).bool()
    batch["label_mask"] = ~labelled & ~batch["pad_mask"]
    complete = batch["label_mask"].sum(1) / lengths < MASKED_SHARE
    batch["day_labelled"] = complete & torch.tensor([d["date"] not in EXCLUDED_DAYS for d in days])
    batch["n_cancel"] = (batch["y_cancel"] * labelled).sum(1).float()
    return batch


def id_dropout(cat, pad):
    """Training only: indices -> <UNK> (design §4.2.3 for flight numbers); a dropped airline drops the flight too."""
    draw = lambda p: (torch.rand(cat.shape[:2], device=cat.device) < p) & ~pad
    airline, airport = draw(AIRLINE_ID_DROPOUT), draw(AIRPORT_ID_DROPOUT)
    flight = draw(FLIGHT_ID_DROPOUT) | airline
    return torch.stack([c.masked_fill(m, UNK) for c, m in zip(cat.unbind(-1), (airline, airport, flight))], -1)


def same_airline(airline, pad):
    """Pairs of real flights of the same known airline; <UNK> airlines are not one airline."""
    known = ~pad & (airline != UNK)
    return (airline[:, None, :] == airline[:, :, None]) & known[:, None, :] & known[:, :, None]


def time_buckets(t):
    """Bucket of t_j - t_i (design §5.4.5) for the [DAY] + flights sequence; [DAY] pairs are bucket 9."""
    d = t[:, None, :] - t[:, :, None]
    b = torch.full_like(d, 4, dtype=torch.long)
    for edge, idx in ((-15, 3), (-45, 2), (-90, 1), (-180, 0)):
        b[d <= edge] = idx
    for edge, idx in ((15, 5), (45, 6), (90, 7), (180, 8)):
        b[d >= edge] = idx
    return F.pad(b, (1, 0, 1, 0), value=N_BUCKETS - 1)


class EncoderLayer(nn.Module):
    """Pre-LN layer with time-gap and same-airline attention biases (design §5.4.3-5.4.5)."""

    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.qkv, self.out = nn.Linear(D_MODEL, 3 * D_MODEL), nn.Linear(D_MODEL, D_MODEL)
        self.ffn = nn.Sequential(nn.Linear(D_MODEL, FFN), nn.GELU(), nn.Linear(FFN, D_MODEL))
        self.drop = nn.Dropout(DROPOUT)
        self.b_time = nn.Parameter(torch.zeros(HEADS, N_BUCKETS))
        self.b_air = nn.Parameter(torch.zeros(HEADS))

    def forward(self, h, bucket, same_airline, mask, use_bias):
        b, n, _ = h.shape
        q, k, v = (x.view(b, n, HEADS, -1).transpose(1, 2) for x in self.qkv(self.ln1(h)).chunk(3, -1))
        bias = mask
        if use_bias:
            bias = bias + self.b_time[:, bucket].permute(1, 0, 2, 3) + self.b_air[None, :, None, None] * same_airline
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)  # scores / sqrt(24) inside
        h = h + self.drop(self.out(a.transpose(1, 2).reshape(b, n, D_MODEL)))
        return h + self.drop(self.ffn(self.ln2(h)))


class DayEncoder(nn.Module):
    def __init__(self, sizes, n_ops, n_wx, film=True, attn_bias=True, day_head=True, flight_emb=True,
                 unidirectional=False, n_recent=0):
        super().__init__()
        self.film_on, self.attn_bias, self.day_head_on, self.flight_emb, self.unidirectional = (
            film, attn_bias, day_head, flight_emb, unidirectional)
        dims = list(EMB.values())
        self.embeddings = nn.ModuleList(nn.Embedding(s, d, padding_idx=0) for s, d in zip(sizes, dims))
        n_emb = sum(dims) - (0 if flight_emb else dims[2])
        self.ops_proj = nn.Sequential(nn.Linear(n_emb + n_ops, D_OPS), nn.LayerNorm(D_OPS), nn.GELU(),
                                      nn.Dropout(DROPOUT))
        self.wx_proj = nn.Sequential(nn.Linear(n_wx, D_WX), nn.LayerNorm(D_WX), nn.GELU())
        self.film = nn.Linear(D_WX, 2 * D_OPS)
        nn.init.zeros_(self.film.weight)  # starts as identity: gamma = beta = 0 (design §5.2.6)
        nn.init.zeros_(self.film.bias)
        self.fuse = nn.Sequential(nn.Linear(D_OPS + D_WX, D_MODEL), nn.LayerNorm(D_MODEL))
        self.time = nn.Linear(2 * PE_FREQS, D_MODEL)
        self.day = nn.Parameter(torch.randn(D_MODEL) * 0.02)
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(LAYERS))
        self.final_ln = nn.LayerNorm(D_MODEL)
        head = lambda: nn.Sequential(nn.Linear(2 * D_MODEL + D_WX + n_recent, HEAD_HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
                                     nn.Linear(HEAD_HIDDEN, 1))
        self.head_cancel, self.head_delay, self.head_minutes = head(), head(), head()
        self.head_day = nn.Sequential(nn.Linear(D_MODEL, DAY_HIDDEN), nn.GELU(), nn.Linear(DAY_HIDDEN, 1),
                                      nn.Softplus())

    def forward(self, batch):
        cat, pad = batch["cat"], batch["pad_mask"]
        if self.training:  # learn the <UNK> rows
            cat = id_dropout(cat, pad)
        emb = [e(cat[..., i]) for i, e in enumerate(self.embeddings) if i < 2 or self.flight_emb]
        e_ops = self.ops_proj(torch.cat(emb + [batch["ops"]], -1))
        e_wx = self.wx_proj(batch["wx"])
        if self.film_on:
            gamma, beta = self.film(e_wx).chunk(2, -1)
            e_ops = (1 + gamma) * e_ops + beta
        z = self.fuse(torch.cat([e_ops, e_wx], -1))
        t = batch["t"]
        freq = (2 * math.pi / 1440) * 2.0 ** torch.arange(PE_FREQS, device=t.device)
        angle = t[..., None] * freq
        pe = torch.stack([angle.sin(), angle.cos()], -1).flatten(-2)  # sin, cos interleaved per frequency
        h = torch.cat([self.day.expand(len(t), 1, -1), z + self.time(pe)], 1)

        b, n = pad.shape
        keep = F.pad(~pad, (1, 0), value=True)  # [DAY] is never padding
        mask = torch.zeros(b, 1, n + 1, n + 1, device=t.device)
        mask = mask.masked_fill(~keep[:, None, None, :], float("-inf"))
        if self.unidirectional:  # ablation: hide later flights (t_j > t_i)
            later = F.pad(t[:, None, :] > t[:, :, None], (1, 0, 1, 0), value=False)
            later[:, 1:, 0] = True  # [DAY] sees the whole day, so flights must not read it either
            mask = mask.masked_fill(later[:, None], float("-inf"))
        bucket = time_buckets(t)
        same = F.pad(same_airline(cat[..., 0], pad), (1, 0, 1, 0), value=False).float()[:, None]
        for layer in self.layers:
            h = layer(h, bucket, same, mask, self.attn_bias)
        h = self.final_ln(h)
        h_day, h_flight = h[:, 0], h[:, 1:]
        day_context = torch.zeros_like(h_day) if self.unidirectional else h_day  # same reason as above
        u = torch.cat([h_flight, day_context[:, None].expand(-1, n, -1), e_wx], -1)
        if "recent" in batch:
            # A different flight's T-60 features may only become available after this flight's cutoff.
            u = torch.cat([u, batch["recent"]], -1)
        z_c = self.head_cancel(u).squeeze(-1)
        z_d = self.head_delay(u).squeeze(-1)
        c_hat = self.head_day(h_day).squeeze(-1)
        z_m = self.head_minutes(u).squeeze(-1)  # log(1 + delay minutes) if operated
        return z_c, z_d, c_hat, z_m


def cancel_focal_loss(logits, labels):
    p = torch.sigmoid(logits)
    p_t = torch.where(labels == 1, p, 1 - p)
    alpha = torch.where(labels == 1, FOCAL_ALPHA, 1 - FOCAL_ALPHA)
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (alpha * (1 - p_t) ** FOCAL_GAMMA * ce).sum() / max(1, labels.numel())


def loss_fn(model, out, batch):
    z_c, z_d, c_hat, z_m = out
    valid = ~batch["pad_mask"] & ~batch["label_mask"]
    y_c, y_d = batch["y_cancel"].float(), batch["y_delay"].float()
    cancel = cancel_focal_loss(z_c[valid], y_c[valid])
    operated = valid & (y_c == 0)
    delay = F.binary_cross_entropy_with_logits(z_d[operated], y_d[operated], reduction="sum")
    delay = delay / operated.sum().clamp_min(1)
    loss = LOSS_WEIGHTS["cancel"] * cancel + LOSS_WEIGHTS["delay"] * delay
    day_labelled = batch["day_labelled"]
    if model.day_head_on and day_labelled.any():
        loss = loss + LOSS_WEIGHTS["day"] * F.huber_loss(c_hat[day_labelled],
                                                       torch.log1p(batch["n_cancel"][day_labelled]), delta=1.0)
    has = batch["has_minutes"]
    if has.any():
        loss = loss + LOSS_WEIGHTS["minutes"] * F.huber_loss(z_m[has], batch["minutes"][has], delta=1.0)
    return loss


def batches(days, rng):
    """16-day batches with 2-3 days of >= 10 cancellations each (design §7.2); ceil(days / 16) per epoch."""
    storm = [i for i, d in enumerate(days) if int((d["y_cancel"] * d["labelled"]).sum()) >= STORM_CANCELS]
    storm_set = set(storm)
    other = [i for i in range(len(days)) if i not in storm_set]
    if len(other) < BATCH_DAYS:
        raise ValueError(f"need at least {BATCH_DAYS} days with fewer than {STORM_CANCELS} cancellations")
    stream = list(rng.permutation(other))
    for _ in range(math.ceil(len(days) / BATCH_DAYS)):
        k = min(int(rng.integers(STORM_PER_BATCH[0], STORM_PER_BATCH[1] + 1)), len(storm))
        picked = list(rng.choice(storm, k, replace=False)) if k else []
        if len(stream) < BATCH_DAYS - k:  # next pass, without the days still waiting: no day twice in a batch
            held = set(stream)
            stream += [i for i in rng.permutation(other) if i not in held]
        picked += stream[:BATCH_DAYS - k]
        stream = stream[BATCH_DAYS - k:]
        yield [days[int(i)] for i in picked]


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def predict(model, days, device):
    """Logits, head C per day and head D, padding dropped."""
    model.eval()
    z_c, z_d, c_hat, z_m = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(days), BATCH_DAYS):
            chunk = days[i:i + BATCH_DAYS]
            a, b, c, m = model(to_device(collate(chunk), device))
            for j, d in enumerate(chunk):
                z_c.append(a[j, :len(d["t"])].cpu())
                z_d.append(b[j, :len(d["t"])].cpu())
                z_m.append(m[j, :len(d["t"])].cpu())
            c_hat.append(c.cpu())
    return torch.cat(z_c), torch.cat(z_d), torch.cat(c_hat), torch.cat(z_m)


def fit_scale(z, y, intercept=False):
    """Temperature (z / T) or Platt (a z + b) by minimising the log loss on validation (design §7.4)."""
    a, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    params = [a, b] if intercept else [a]
    opt = torch.optim.LBFGS(params, lr=0.1, max_iter=200)
    scaled = lambda: z * a.exp() + (b if intercept else 0)

    def step():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(scaled(), y)
        loss.backward()
        return loss
    opt.step(step)
    return float(a.exp()), float(b)


def flat(days, key):
    return np.concatenate([d[key].numpy() if torch.is_tensor(d[key]) else d[key] for d in days])


def pick_alerts(p_cancel, cancelled):
    """Alert thresholds from the validation PR curve (design §7.5): 유력 is the lowest threshold with precision >= 0.5,
    주의 the highest with recall >= 0.8 (never above 유력); a level without such a threshold keeps its initial value."""
    out = dict(ALERTS)
    if cancelled.any():
        precision, recall, thresholds = precision_recall_curve(cancelled, p_cancel)
        for name, (metric, target) in ALERT_TARGETS.items():
            ok = thresholds[(precision if metric == "precision" else recall)[:-1] >= target]
            if len(ok):
                out[name] = float(ok.min() if metric == "precision" else ok.max())
    out["주의"] = min(out["주의"], out["유력"])
    return out


def alert_stats(p_cancel, cancelled, alerts):
    out = {}
    for name, cut in alerts.items():
        flagged = p_cancel >= cut
        out[name] = {"threshold": round(cut, 5), "flagged": int(flagged.sum()),
                     "precision": round(float(cancelled[flagged].mean()), 4) if flagged.any() else None,
                     "recall": round(float(cancelled[flagged].sum() / max(1, cancelled.sum())), 4)}
    return out


def clean(x):
    """NaN -> None so the result file stays standard JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


def evaluate(p, y, dates, c_hat_by_day, rng, alerts=ALERTS):
    """p: (n, 3) in (cancel, delay, on time); y: 0 on time, 1 delayed, 2 cancelled; only scored flights."""
    def core(idx):
        return probability_metrics(p[idx], y[idx])

    out = {k: round(float(v), 4) for k, v in core(np.arange(len(y))).items()}
    risk = p[:, 0]
    k = max(1, int(0.05 * len(y)))
    cutoff = np.partition(risk, len(y) - k)[len(y) - k]
    above, tied = risk > cutoff, risk == cutoff
    cancelled = y == 2
    caught = (cancelled & above).sum() + (cancelled & tied).sum() * (k - above.sum()) / tied.sum()
    out["recall_cancel_top5pct"] = round(float(caught / max(1, cancelled.sum())), 4)
    out["cancel_alerts"] = alert_stats(p[:, 0], y == 2, alerts)
    edges = np.linspace(0, 1, 11)
    out["calibration"] = {}
    for col, label in ((0, "cancel"), (1, "delay")):
        bins = np.clip(np.digitize(p[:, col], edges) - 1, 0, 9)
        out["calibration"][label] = [{"bin": f"{edges[k]:.1f}-{edges[k + 1]:.1f}", "n": int((bins == k).sum()),
                                      "predicted": round(float(p[bins == k, col].mean()), 4),
                                      "actual": round(float((y[bins == k] == (2 if col == 0 else 1)).mean()), 4)}
                                     for k in range(10) if (bins == k).any()]
    day = cancellation_by_day(dates, p[:, 0], y == 2)
    day["head_c"] = pd.Series(c_hat_by_day, dtype=float).reindex(day.index).pipe(np.expm1)  # NaN without head C
    out["day_cancel"] = {"mae_expected": round(float((day["expected"] - day["actual"]).abs().mean()), 3),
                         "r_expected": round(float(day[["expected", "actual"]].corr().iloc[0, 1]), 4),
                         "r_head_c": round(float(day[["head_c", "actual"]].corr().iloc[0, 1]), 4),
                         "largest": [{"date": d, "actual": int(r.actual), "expected": round(float(r.expected), 1),
                                      "head_c": round(float(r.head_c), 1)}
                                     for d, r in day.sort_values("actual", ascending=False).head(5).iterrows()]}
    by_day = pd.Series(np.arange(len(y))).groupby(dates).apply(np.array).to_list()
    draws = [core(np.concatenate([by_day[i] for i in rng.integers(0, len(by_day), len(by_day))]))
             for _ in range(BOOTSTRAP)]  # day-block bootstrap (design §9)
    out["ci95"] = {k: [round(float(np.nanpercentile([d[k] for d in draws], q)), 4) for q in (2.5, 97.5)]
                   for k in draws[0]}
    out["flights"], out["days"] = int(len(y)), len(by_day)
    return out


def base_rate(train, rows):
    """Comparison model: airline x hour x month cancellation and delay-if-operated rates of the training
    rows, shrunk to the overall rate; returns p in (cancel, delay, on time) for rows."""
    key = lambda d: [d["airline_code"], d["t"] // 60, d["schd_date"].str[5:7]]
    labelled = train[train["labelled"]]
    operated = labelled[labelled["y_cancel"] == 0]
    target = pd.MultiIndex.from_arrays(key(rows))

    def rate(d, y):
        overall = d[y].mean()
        g = d.groupby(key(d))[y].agg(["sum", "count"])
        shrunk = (g["sum"] + BASE_RATE_SHRINK * overall) / (g["count"] + BASE_RATE_SHRINK)
        return shrunk.reindex(target).fillna(overall).to_numpy()

    p_c, p_d = rate(labelled, "y_cancel"), rate(operated, "y_delay")
    return np.stack([p_c, (1 - p_c) * p_d, (1 - p_c) * (1 - p_d)], 1)


def base_minutes(train, rows):
    """Base-rate delay minutes: airline x hour x month mean of log(1 + minutes) of the operated training flights,
    shrunk to the overall mean like base_rate."""
    key = lambda d: [d["airline_code"], d["t"] // 60, d["schd_date"].str[5:7]]
    d = train[train["has_minutes"]]
    overall = d["minutes"].mean()
    g = d.groupby(key(d))["minutes"].agg(["sum", "count"])
    shrunk = (g["sum"] + BASE_RATE_SHRINK * overall) / (g["count"] + BASE_RATE_SHRINK)
    return np.expm1(shrunk.reindex(pd.MultiIndex.from_arrays(key(rows))).fillna(overall).to_numpy())


def evaluate_minutes(pred, actual, delayed):
    """pred, actual: minutes (early = 0) of scored operated flights; delayed: status is delayed."""
    err = np.abs(pred - actual)
    rank = pd.Series(pred).corr(pd.Series(actual), method="spearman")
    return {"flights": int(len(actual)), "mae": round(float(err.mean()), 2), "median_ae": round(float(np.median(err)), 2),
            "mae_delayed": round(float(err[delayed].mean()), 2), "mae_on_time": round(float(err[~delayed].mean()), 2),
            "mae_log1p": round(float(np.abs(np.log1p(pred) - np.log1p(actual)).mean()), 4),
            "spearman": round(float(rank), 4), "mean_pred": round(float(pred.mean()), 2),
            "mean_actual": round(float(actual.mean()), 2)}


def make_model(prep, args, device):
    return DayEncoder(prep.sizes, len(prep.ops), len(prep.wx), film=not args.no_film, attn_bias=not args.no_attn_bias,
                      day_head=not args.no_day_head, flight_emb=not args.no_flight_emb,
                      unidirectional=args.unidirectional).to(device)


def train_epoch(model, days, opt, schedule, rng, device, criterion=loss_fn):
    model.train()
    for chunk in batches(days, rng):
        batch = to_device(collate(chunk), device)
        loss = criterion(model, model(batch), batch)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        schedule.step()


def ratio_fold(dates):
    """Use the closest 70% and 85% cumulative flight counts at whole-day boundaries."""
    counts = dates.value_counts().sort_index()
    if len(counts) < 3:
        raise ValueError("ratio split requires at least three service dates")
    cumulative = counts.cumsum().to_numpy()
    total = cumulative[-1]
    valid_start = int(np.abs(cumulative[:-2] - 0.70 * total).argmin()) + 1
    test_start = valid_start + int(np.abs(cumulative[valid_start:-1] - 0.85 * total).argmin()) + 1
    return "ratio", counts.index[0], counts.index[valid_start], counts.index[test_start], counts.index[-1]


def run_fold(df, ops, wx, fold, args, device, seed=0):
    name, train_from, valid_from, test_from, test_to = fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dates = df["schd_date"]
    train = df[(dates >= train_from) & (dates < valid_from)]
    valid = df[(dates >= valid_from) & (dates < test_from)]
    test = df[(dates >= test_from) & (dates <= test_to)]
    prep = Prep(train, ops, wx)
    train_days, valid_days, test_days = prep.days(train), prep.days(valid), prep.days(test)
    scored = scored_days(df)
    model = make_model(prep, args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = args.epochs * math.ceil(len(train_days) / BATCH_DAYS)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def outcome(days):
        return np.select([flat(days, "y_cancel") == 1, flat(days, "y_delay") == 1], [2, 1], 0)

    def scored_mask(days):
        d = np.concatenate([[x["date"]] * len(x["t"]) for x in days])
        return flat(days, "labelled") & np.isin(d, list(scored)), d

    def probabilities(z_c, z_d, cal):
        p_c = torch.sigmoid(z_c * cal["cancel"][0] + cal["cancel"][1])
        p_d = torch.sigmoid(z_d * cal["delay"][0] + cal["delay"][1])
        return torch.stack([p_c, (1 - p_c) * p_d, (1 - p_c) * (1 - p_d)], 1).numpy(), p_d.numpy()

    v_ok, _ = scored_mask(valid_days)
    v_y = outcome(valid_days)
    best, best_epoch, state, wait, history = -1.0, 0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, train_days, opt, schedule, rng, device)
        z_c, z_d, *_ = predict(model, valid_days, device)
        p, _ = probabilities(z_c, z_d, {"cancel": (1.0, 0.0), "delay": (1.0, 0.0)})
        score = 0.5 * average_precision_score(v_y[v_ok] == 2, p[v_ok, 0]) + \
            0.5 * average_precision_score(v_y[v_ok] == 1, p[v_ok, 1])
        history.append(round(float(score), 5))
        print(json.dumps({"fold": name, "epoch": epoch, "valid_score": history[-1]}), flush=True)
        if score > best:
            best, best_epoch, state, wait = score, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:  # design §7.3: 10 epochs without improvement
                break
    model.load_state_dict(state)

    z_c, z_d, *_ = predict(model, valid_days, device)
    # Calibration uses every labelled flight, the not-scored days too: their flight labels are valid and in the 2025 fold
    # they hold 347 of the 1,307 validation cancellations (design §9 drops them from evaluation only).
    lab = torch.from_numpy(flat(valid_days, "labelled"))
    yc, yd = torch.from_numpy(flat(valid_days, "y_cancel")).float(), torch.from_numpy(flat(valid_days, "y_delay")).float()
    operated = lab & (yc == 0)
    t_c, t_d = fit_scale(z_c[lab], yc[lab]), fit_scale(z_d[operated], yd[operated])
    cal = {"cancel": t_c, "delay": t_d, "method": "temperature"}
    mean_pred = float(torch.sigmoid(z_c[lab] * t_c[0]).mean())
    actual = float(yc[lab].mean())
    if actual > 0 and abs(mean_pred - actual) / actual > PLATT_TOLERANCE:
        cal["cancel"], cal["method"] = fit_scale(z_c[lab], yc[lab], intercept=True), "platt (cancel)"

    result = {"split": {"train": [train_from, valid_from], "valid": [valid_from, test_from], "test": [test_from, test_to]},
              "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
              "days": {"train": len(train_days), "valid": len(valid_days), "test": len(test_days)},
              "parameters": sum(p.numel() for p in model.parameters()), "epochs_run": len(history),
              "best_epoch": best_epoch, "valid_score": history,
              "calibration": {"method": cal["method"], "cancel_scale_bias": cal["cancel"], "delay_scale_bias": cal["delay"],
                              "valid_mean_cancel_temperature": round(mean_pred, 5), "valid_actual_cancel": round(actual, 5)}}
    z_c, z_d, *_ = predict(model, valid_days, device)
    p, _ = probabilities(z_c, z_d, cal)
    alerts = pick_alerts(p[v_ok, 0], v_y[v_ok] == 2)
    result["alerts"] = {"thresholds": alerts, "initial": ALERTS, "targets": ALERT_TARGETS}
    tables = []
    for part, days, rows in (("valid", valid_days, valid), ("test", test_days, test)):
        z_c, z_d, c_hat, z_m = predict(model, days, device)
        p, p_d = probabilities(z_c, z_d, cal)
        minutes = np.expm1(z_m.numpy()).clip(min=0)
        ok, d = scored_mask(days)
        y = outcome(days)
        c_by_day = dict(zip([x["date"] for x in days], c_hat.numpy())) if model.day_head_on and LOSS_WEIGHTS["day"] else {}
        result[part] = evaluate(p[ok], y[ok], d[ok], c_by_day, rng, alerts)
        result[part]["label_coverage_by_day"] = {
            x["date"]: {"labelled": int(x["labelled"].sum()), "scheduled": len(x["t"]), "scored": x["date"] in scored}
            for x in days
        }
        result[part]["cancel_alerts_initial"] = alert_stats(p[ok, 0], y[ok] == 2, ALERTS)
        assert (rows["id"].to_numpy() == flat(days, "id")).all()  # days keep the row order of the frame
        result[part]["base_rate"] = evaluate(base_rate(train, rows)[ok], y[ok], d[ok], {}, rng)
        m_ok = ok & flat(days, "has_minutes")
        actual_min, late = np.expm1(flat(days, "minutes")[m_ok]), (y == 1)[m_ok]
        result[part]["delay_minutes"] = {"model": evaluate_minutes(minutes[m_ok], actual_min, late),
                                         "base_rate": evaluate_minutes(base_minutes(train, rows)[m_ok], actual_min, late)}
        alert = np.select([p[:, 0] >= alerts["유력"], p[:, 0] >= alerts["주의"]], ["유력", "주의"], "없음")
        tables.append(pd.DataFrame({"id": flat(days, "id"), "split": part, "p_cancel": p[:, 0], "p_delay": p[:, 1],
                                    "p_on_time": p[:, 2], "p_delay_if_operated": p_d,
                                    "pred_delay_min_if_operated": minutes, "cancel_alert": alert,
                                    "label_masked": ~flat(days, "labelled")}))
    result["valid"]["note"] = "in-sample: this period picks the epoch, the calibration and the alert thresholds"
    return result, pd.concat(tables).assign(fold=name)


def experiment_settings(ops, wx, args, seed):
    return {"model_version": MODEL_VERSION, "feature_columns": {"ops": ops, "wx": wx},
            "variant": [flag for flag in ABLATIONS if getattr(args, flag)] or ["full"],
            "seed": seed, "loss_weights": dict(LOSS_WEIGHTS)}


def run_final(df, ops, wx, args, device, reference, seed=0):
    """Model for prediction use: every day from 2023-01-01 to the last labelled day. No period is left to pick the epoch,
    the calibration and the alert thresholds, so they come from the main split run with the same flags (validation
    2026-01..10, winter and summer); holding out the last months instead would tie them to one season."""
    ref = json.loads(reference.read_text())
    settings = experiment_settings(ops, wx, args, seed)
    different = [key for key, value in settings.items() if ref.get(key) != value]
    if different:
        raise ValueError(f"incompatible main result ({', '.join(different)}); run --split main with the same settings")
    fold = ref["folds"]["main"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prep = Prep(df, ops, wx)
    days = prep.days(df)
    model = make_model(prep, args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Same learning-rate path as the main run (cosine over its planned epochs), stopped at its best epoch.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ref["epochs_planned"] * math.ceil(len(days) / BATCH_DAYS))
    for epoch in range(1, fold["best_epoch"] + 1):
        train_epoch(model, days, opt, schedule, rng, device)
        print(json.dumps({"fold": "final", "epoch": epoch, "of": fold["best_epoch"]}), flush=True)
    calibration = {"cancel": fold["calibration"]["cancel_scale_bias"], "delay": fold["calibration"]["delay_scale_bias"],
                   "method": fold["calibration"]["method"]}
    return {**settings, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "prep": prep.state(),
            "model": {"sizes": prep.sizes, "film": not args.no_film, "attn_bias": not args.no_attn_bias,
                      "day_head": not args.no_day_head, "flight_emb": not args.no_flight_emb,
                      "unidirectional": args.unidirectional},
            "calibration": calibration, "alerts": fold["alerts"]["thresholds"], "epochs": fold["best_epoch"],
            "train": [df["schd_date"].min(), df["schd_date"].max()], "days": len(days),
            "reference": str(reference.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=[*SPLITS, "ratio", "final"], default="main")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--flights", type=Path, help="Flight dataset CSV (default: Data/flight/dataset.csv)")
    parser.add_argument("--inputs", type=Path, help="Feature CSV or gzip CSV (default: Data/model/dl_inputs.csv.gz)")
    parser.add_argument("--seed", type=int, default=0, help="initialisation and batch order; result names get _seedN for N > 0")
    parser.add_argument("--day-weight", type=float, default=LOSS_WEIGHTS["day"],
                        help="loss weight of head C (design 0.1); other values add _dayW to the result names")
    parser.add_argument("--with-proposed", action="store_true", help="separate model: also the 19 proposed ops features")
    parser.add_argument("--with-warnings", action="store_true", help="separate model: also the 7 weather warning flags")
    for flag in ABLATIONS:
        parser.add_argument(f"--{flag.replace('_', '-')}", action="store_true", help="ablation (design §9)")
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    df, ops, wx = load(args.with_proposed, args.with_warnings, flights_path=args.flights, inputs_path=args.inputs)
    inputs = "".join(f"_{k}" for k, on in (("proposed", args.with_proposed), ("warnings", args.with_warnings)) if on)
    LOSS_WEIGHTS["day"], design_day = args.day_weight, LOSS_WEIGHTS["day"]
    settings = experiment_settings(ops, wx, args, args.seed)
    variant = "".join(f"_{flag}" for flag in ABLATIONS if getattr(args, flag))
    weight = f"_day{args.day_weight}" if args.day_weight != design_day else ""
    seed = f"_seed{args.seed}" if args.seed else ""
    name = lambda split: f"day_transformer_{MODEL_VERSION}{inputs}_{split}{variant}{weight}{seed}"
    out = OUT / MODEL_VERSION / f"{inputs.lstrip('_') or 'base'}{variant}{weight}"
    out.mkdir(parents=True, exist_ok=True)
    if args.split == "final":
        reference = out / f"{name('main')}.json"
        if not reference.exists():
            parser.error(f"{reference.relative_to(ROOT)} is missing: run --split main with the same flags first")
        checkpoint = run_final(df, ops, wx, args, device, reference, args.seed)
        torch.save(checkpoint, out / f"{name('final')}.pt")
        summary = {k: v for k, v in checkpoint.items() if k not in ("state_dict", "prep")}
        (out / f"{name('final')}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(summary, ensure_ascii=False))
        return
    results = {**settings,
               "design": "Code/model/transformer/제주공항 0530 딥러닝 아키텍처 상세 설계도 (인코더·FFN 보강판, 논문 문체).html",
               "inputs": {"ops": len(ops), "wx": len(wx), "warnings": sum(c in WARNINGS for c in wx)}, "epochs_planned": args.epochs,
               "excluded_days": sorted(set(df["schd_date"]) - scored_days(df)), "folds": {}}
    tables = []
    folds = [ratio_fold(df["schd_date"])] if args.split == "ratio" else SPLITS[args.split]
    for fold in folds:
        results["folds"][fold[0]], table = run_fold(df, ops, wx, fold, args, device, args.seed)
        tables.append(table)
    (out / f"{name(args.split)}.json").write_text(
        json.dumps(clean(results), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pd.concat(tables).to_csv(out / f"{name(args.split)}_predictions.csv.gz", index=False, float_format="%.6f")
    print(json.dumps(clean({k: v["test"] for k, v in results["folds"].items()}), ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
