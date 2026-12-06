"""Export coverage on a common observation denominator and preserve distinct evidence counts."""
from collections import Counter, defaultdict
import argparse
import csv
import json

from .common import BASELINE, COUNT_KEYS, HERE, RUN, SUSTAINED, Catalog, old_release_counts, rates


def write_table(name,rows):
    with (HERE/name).open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def collected_waves(waves,public_rates):
    catalog=Catalog(waves)
    total=defaultdict(Counter)
    for source in catalog.source:
        row=catalog.get(source)
        for profile in ("all",row["profile"]):
            counts=total[row["wave"],profile]
            counts.update({k:row["c"].get(k,0) for k in COUNT_KEYS})
            counts["games"]+=1
            counts["observations"]+=row["steps"]+1
    output=[]
    for (wave,profile),counts in sorted(total.items()):
        for key in COUNT_KEYS:
            v2,v3=public_rates[key]
            density=1e6*counts[key]/counts["observations"]
            output.append(dict(wave=wave,profile=profile,games=counts["games"],observations=counts["observations"],
                event=key,count=counts[key],per_million=density,v2_per_million=v2,v3_per_million=v3,
                vs_v2=density/v2 if v2 else None,vs_v3=density/v3 if v3 else None))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--waves",nargs="+",help="Also compare raw collection waves and controller families")
    args=p.parse_args()
    audit=json.loads((RUN/"training_audit.json").read_text())
    hist=json.loads(BASELINE.read_text())["history"]
    old2,old3=hist["v2"],hist["v3"]
    for name,record in (("v2",old2),("v3",old3)):
        record["events"].update(old_release_counts(name))
        record["per_million"].update({k:record["events"][k]*1e6/record["observations"] for k in SUSTAINED})
    actual=audit["actual_optimizer_exposures"]
    distinct=audit["unique_factual_and_alternate"]
    floor,_=rates()
    rows=[]
    for name in COUNT_KEYS:
        v2=old2["per_million"].get(name,0)
        v3=old3["per_million"].get(name,0)
        rate=actual["rates_per_million"][name]
        physical=audit["physical_event_counts"].get(name,0)
        rows.append(dict(event=name,v2_observations=old2["observations"],v3_observations=old3["observations"],
            v2_events=old2["events"].get(name,0),v3_events=old3["events"].get(name,0),
            v2_per_million=v2,v3_per_million=v3,new_physical_events=physical,
            new_physical_per_million=1e6*physical/audit["train_observations"],
            new_distinct_events=distinct["factual_events"].get(name,0)+distinct["alternate_events"].get(name,0),
            new_emitted_events=actual["events"].get(name,0),new_emitted_per_million=rate,
            emitted_vs_v2=rate/v2 if v2 else None,emitted_vs_v3=rate/v3 if v3 else None,
            minimum_per_million=1e6*floor[name] if name in floor else None))
    write_table("event_comparison.csv",rows)
    if args.waves:
        public={r["event"]:(r["v2_per_million"],r["v3_per_million"]) for r in rows}
        write_table("wave_comparison.csv",collected_waves(args.waves,public))


if __name__=="__main__":main()
