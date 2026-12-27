"""A bounded matched experiment started from a completed AP1. Private outputs only.

Run from the repository root under the same guard as the pretraining job.
Keep resumable training state and evaluation weights separately under run/.
No queueing or automatic adoption.
"""

import argparse, time, datetime, os, shutil, json, gc
from pathlib import Path
from context import (
    M,
    TR,
    D,
    B,
    torch,
    np,
    MODE,
    BASE,
    DIR,
    configuration,
    install,
    to_device,
    identity,
    fingerprint,
    ACTORS,
    EXPANDED,
    save,
)
from lessons import build, lesson
from policy import Learners

S = 64
TERMINAL = 15625
ROOT = Path("/tmp") / ("saccade-27dec-aw1-" + str(os.getuid()))
RECOVERY = DIR / "recovery"
MODE_ACTOR = MODE + "+taps"


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def parent():
    path = BASE / "ckpt_10.pt"
    assert path.exists() and path.samefile(BASE / "latest.pt")
    log = [json.loads(line) for line in (BASE / "log.jsonl").read_text().splitlines()]
    assert [r["checkpoint"] for r in log if "monitor" in r] == list(range(1, 11))
    assert log[-1]["frames"] == 25600000 and log[-1]["update"] == TERMINAL and log[-1]["checkpoint"] == 10
    return path


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def config():
    return configuration(MODE)


def table(out):
    return out / "log.jsonl"


def args_valid(tag):
    assert tag and tag.replace("_", "").isalnum() and not tag.startswith(".")
    return tag


def write_blob(obj, path):
    # Every *.pt write is in the new study. Never use the AP1 writer's
    # compact-snapshot convention on the AW1 state.
    assert path.parent.resolve().parent in (DIR.resolve(), RECOVERY.resolve())
    tmp = path.with_suffix(".pending")
    torch.save(obj, tmp)
    tmp.replace(path)


class Trial:
    def __init__(self, settings, dev):
        self.opt = settings
        self.micro = settings.micro
        assert self.micro in (2, 4, 8, 16)
        self.dev = dev
        self.cfg = cfg = config()
        self.seed = 1
        self.folder = folder = RECOVERY / args_valid(settings.tag)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        assert folder.resolve().parent == RECOVERY and folder.stat().st_uid == os.getuid()
        last = folder / "latest.pt"
        self.start_fresh = not last.exists()
        self.hash = TR.file_sha256(parent())
        self.extra = identity()
        self.prov = {**TR.run_provenance(cfg), "kernels": TR.pin_kernels()}
        data = checkpoint(parent() if self.start_fresh else last)
        TR.validate_resume(data, cfg, 1, self.prov)
        assert self.prov["kernels"] == data["provenance"]["kernels"]
        assert "opt" in data and "streams" in data and not data.get("evaluation_only")
        if self.start_fresh:
            assert data["state"]["update"] == TERMINAL and data["state"]["frames"] == 25600000
            assert not ("motor" in data or "watch" in data)
            assert not any(k.startswith("motor.") for k in data["model"])
            assert "aw1" not in data and not any(folder.iterdir())
        else:
            run = data["aw1"]
            assert run["parent"] == self.hash and self.extra == run["code"]
            assert run["micro"] == self.micro and run["budget"] == settings.budget
            assert tuple(run["actors"]) == (EXPANDED if settings.expanded else ACTORS)
        torch.manual_seed(1)
        d = cfg["data"]
        self.n = d["streams"]
        self.p = d["context_prefix"]
        assert self.n == 16 and self.p == 8
        eps = D.load_split(cfg)["train"]
        self.tape = build(eps, self.n, self.p, 1, cfg)
        self.tape.load_state(data["streams"])
        self.model = m = M.M0(cfg).to(dev)
        m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
        m.load_state_dict(data["model"])
        m.train()
        w = cfg["optimizer"]
        self.adam = torch.optim.AdamW(m.param_groups(), lr=w["lr"], betas=tuple(w["betas"]), eps=w["eps"])
        self.adam.load_state_dict(data["opt"])
        self.ctrl = TR.Controller(m, cfg, folder, dev, 1)
        eye = data["fixation_controller"]
        if self.start_fresh:
            # Keep published/candidate parameters, training, mixture, scale
            # and replay. Only the new log and trace have different offsets.
            eye = dict(eye, trace_rows=0, log_bytes=0)
        self.ctrl.load_state(eye)
        self.f = m.denoiser.place.fields
        longest = max(sum(eps[j].T + 1 for j in g) for g in D.worlds(eps))
        capacity = longest + self.p + max(d["chunk_steps"])
        self.bank = m.denoiser.place.store(self.n, capacity, dev, blank=self.p)
        m.belief.recollection.room = capacity
        self.bank.load(data["place"])
        self.st = data["state"].copy()
        self.carry, self.cache, self.record = to_device([data[k] for k in ("carry", "cache", "record")], dev)
        self.learner = Learners(
            m, cfg, settings.budget, seed=settings.init, kinds=EXPANDED if settings.expanded else ACTORS
        )
        self.count = 0 if self.start_fresh else data["aw1"]["turn"]
        self.digest = "0" * 64 if self.start_fresh else data["aw1"]["tape_sha256"]
        self.lessons = "0" * 64 if self.start_fresh else data["aw1"]["lesson_sha256"]
        assert self.st["update"] == TERMINAL + self.count
        assert self.st["frames"] == 25600000 + self.count * 16 * S
        assert self.st["frames"] < 28160000
        if not self.start_fresh:
            self.learner.load(data["aw1"]["learners"])
            with table(folder).open("r+b") as h:
                assert h.seek(0, 2) >= data["aw1"]["log_bytes"]
                h.truncate(data["aw1"]["log_bytes"])
        self.log = table(folder).open("a")
        self.rows = np.array_split(np.arange(self.n), self.micro)
        ix = np.asarray(self.learner.watch)
        assert np.array_equal(np.bincount(np.array(self.tape.pool)[ix]), [4, 4])
        # Construction is finished. The world's next random draw must be
        # the same as if no policies had been added.
        torch.set_rng_state(data["rng"]["cpu"].cpu())
        torch.cuda.set_rng_state(data["rng"]["cuda"].cpu())
        proof = {}
        now = dict(
            model=m.state_dict(),
            carry=self.carry,
            cache=self.cache,
            record=self.record,
            streams=self.tape.state(),
            rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
            opt=self.adam.state_dict(),
            fixation_controller=self.ctrl.state(),
        )
        for key, t in now.items():
            proof[key] = fingerprint(t)
            assert proof[key] == fingerprint(eye if key == "fixation_controller" else data[key]), key
        for key, x in data["place"].items():
            restored = getattr(self.bank, key)
            actual = restored[:, :, : self.bank.t] if key == "value" else restored[:, : self.bank.t]
            assert torch.equal(actual.cpu(), x), key
        proof["place"] = fingerprint(data["place"])
        if not self.start_fresh:
            proof["actor"] = fingerprint(self.learner.state())
            assert proof["actor"] == fingerprint(data["aw1"]["learners"]), "policies"
        self.attest = dict(
            parent=self.hash,
            turn=self.count,
            proof=proof,
            labels=self.learner.labels,
            tape=self.digest,
            lessons=self.lessons,
            init=settings.init,
            utc=utc(),
            eye=[self.ctrl.labelled, self.ctrl.version, self.ctrl.served_version],
            code=self.extra,
            streams=ix,
            available=int(self.bank.t),
        )
        save(f"restore_{self.count}", self.attest, folder)
        print(utc(), "verified", self.count, self.hash[:16], self.attest["eye"], self.bank.t, flush=True)
        del data, eye, now
        gc.collect()
        torch.cuda.empty_cache()

    def step(self, verify):
        u = self.count + 1
        start = time.monotonic()
        m, st, p, dev = self.model, self.st, self.p, self.dev
        c, y = lesson(self.tape, S)
        self.bank.room(S, p)
        self.f.join(st["frames"])
        with torch.no_grad(), TR.autocast(dev, self.cfg):
            now = {
                k: torch.as_tensor(c[k][:, p - 1 : p + 1], device=dev)
                for k in ("reward", "terminated", "first", "valid", "prev_action")
            }
            m.denoiser.place.settle(
                self.bank,
                now,
                1,
                m.outcome.surprise(self.cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]),
            )
            past = m.belief.recollection.past(self.bank, m.belief.recollection.room)
        self.ctrl.prepare(
            c, self.tape, (*self.carry[:-1], past), self.cache, self.record, st["frames"], st["update"]
        )
        del past
        self.lessons = fingerprint([self.lessons, *[c[k] for k in ("episode", "ts", "action", "reward")], y])
        self.digest = fingerprint(
            [self.digest, *[c[k] for k in ("episode", "ts", "action", "reward", "fixation")], y]
        )
        w = self.cfg["optimizer"]
        factor = TR.lr_factor(st["frames"], self.cfg)
        for g in self.adam.param_groups:
            g["lr"] = w["lr"] * factor * g["lr_scale"]
        self.adam.zero_grad(set_to_none=True)
        boot = TR.bootstrap_rows(self.cfg, 1, st["update"])
        self.learner.begin(u, y)
        totals = []
        self.f.watching = True
        for rows in self.rows:
            local = self.bank.lanes(slice(rows[0], rows[-1] + 1))
            view = []
            terms, new, self.cache[rows], self.record[rows] = TR.p1_losses(
                m,
                D.select(c, rows),
                M.carry_rows(self.carry, rows),
                self.cache[rows],
                self.cfg,
                boot[rows],
                st["update"],
                self.record[rows],
                local,
                gaze_credit=self.ctrl.capture(rows),
                aside=view,
            )
            assert len(view) == 1
            loss = (m.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"]) / self.micro
            self.f.felt.clear()
            loss.backward()
            M.carry_put(self.carry, rows, new)
            totals.append(
                torch.stack([terms[k].detach() for k in ("g1", "reward", "reward_forecast", "cont", "movement")])
            )
            del terms, loss, new
            self.learner.observe(view[0], local, rows, verify=verify)
            del local, view
        self.f.publish()
        self.bank.t += S
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), w["grad_clip"], error_if_nonfinite=True))
        valid = int(c["valid"][:, p:].sum())
        assert valid == S * self.n
        self.ctrl.learn(valid)
        self.adam.step()
        actors = self.learner.finish()
        st["frames"] += valid
        self.count = u
        st["update"] += 1
        scores = torch.stack(totals).mean(0).tolist()
        row = dict(
            turn=u,
            update=st["update"],
            frames=st["frames"],
            norm=gn,
            world=scores,
            world_lr=w["lr"] * factor,
            memory=self.bank.t,
            first=int(c["first"][:, p:].sum()),
            checked=verify,
            eye=(self.ctrl.labelled, self.ctrl.version, self.ctrl.served_version),
            peak=torch.cuda.max_memory_allocated() / 2**30,
            digest=self.digest,
            lessons=self.lessons,
            elapsed=time.monotonic() - start,
            utc=utc(),
            **actors,
        )
        self.log.write(json.dumps(row, allow_nan=False) + "\n")
        self.log.flush()
        if u <= 5 or u % 10 == 0:
            print(
                utc(),
                u,
                actors["labels"],
                [round(x[0], 4) for x in actors["scores"].values()],
                round(row["peak"], 3),
                round(row["elapsed"], 3),
                flush=True,
            )
        return row

    def persist(self):
        self.log.flush()
        e = self.ctrl.state()
        ck = dict(
            model=self.model.state_dict(),
            opt=self.adam.state_dict(),
            streams=self.tape.state(),
            carry=self.carry,
            cache=self.cache,
            record=self.record,
            place=self.bank.state(self.p),
            cfg=self.cfg,
            world_seed=1,
            provenance=self.prov,
            rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
            state=self.st,
            fixation_controller=e,
            aw1=dict(
                turn=self.count,
                micro=self.micro,
                actors=tuple(self.learner.nets),
                learners=self.learner.state(),
                tape_sha256=self.digest,
                lesson_sha256=self.lessons,
                init=self.opt.init,
                parent=self.hash,
                code=self.extra,
                budget=self.opt.budget,
                log_bytes=table(self.folder).stat().st_size,
            ),
        )
        assert shutil.disk_usage(self.folder).free > (2.0 if self.opt.expanded else 1.6) * 2**30
        write_blob(ck, self.folder / "latest.pt")
        print(utc(), "saved", self.count, (self.folder / "latest.pt").stat().st_size, flush=True)
        if self.count == self.opt.budget:
            dst = DIR / self.opt.tag
            dst.mkdir(exist_ok=True)
            snap = {k: ck[k] for k in ("cfg", "model", "state", "provenance")}
            snap["fixation_controller"] = {k: v for k, v in e.items() if k not in ("optimizer", "anchor", "buffer")}
            snap["actors"] = ck["aw1"]["learners"]["agents"]
            snap["origin"] = {k: v for k, v in ck["aw1"].items() if k != "learners"}
            snap["origin"]["labels"] = self.learner.labels
            assert shutil.disk_usage(dst).free > (760 if self.opt.expanded else 500) * 2**20
            write_blob(snap, dst / "actors.pt")
            for f in [
                *self.folder.glob("restore_*.json"),
                table(self.folder),
                self.folder / "predictive_gaze.jsonl",
            ]:
                shutil.copy2(f, dst / f.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--budget", required=True, type=int)
    p.add_argument("--init", type=int, default=1226, choices=(1226, 3319))
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--stop", type=int)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--interval", type=int, default=128)
    args = p.parse_args()
    assert torch.cuda.is_available() and os.environ["MAMBA_DETERMINISTIC"] == "1"
    assert 0 < args.budget <= 1250 and 0 < (args.stop or args.budget) <= args.budget
    assert DIR.resolve() == DIR and not RECOVERY.is_symlink() and args.tag != RECOVERY.name
    RECOVERY.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert RECOVERY.stat().st_uid == os.getuid()
    assert shutil.disk_usage(RECOVERY).free > 4 * 2**30
    torch.cuda.set_per_process_memory_fraction(0.87)
    B.provenance()
    with install(MODE_ACTOR):
        t = Trial(args, torch.device("cuda"))
        if args.verify_only:
            assert not t.start_fresh
        else:
            stop = args.stop or args.budget
            assert t.count < stop
            while t.count < stop:
                t.step(t.count < 2 or t.count % args.interval == 0)
                if t.count % args.interval == 0 or t.count == stop:
                    t.persist()
        t.log.close()
        print(utc(), "finished", t.count, flush=True)


if __name__ == "__main__":
    main()
