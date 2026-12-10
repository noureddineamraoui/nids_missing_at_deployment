#!/usr/bin/env python
"""Edge-IIoTset pcaps -> Zeek flows in the TON_IoT network schema, labelled from the authors' CSVs.

Steps (one pcap at a time, resumable):
  1. zeek -C -r <pcap> LogAscii::use_json=T   -> conn / dns / http / ssl / weird logs
  2. one row per conn uid; the first dns / http / ssl / weird record of the uid is joined
     (TON_IoT processed-network layout, TON_IoT conventions for absent fields)
  3. labels
       Normal traffic/<sensor>/<sensor>.pcap         -> every flow 'normal'
       Attack traffic/<Attack>_attack.pcap            -> by IP pair, from <Attack>_attack.csv:
         the authors label every packet (Attack_label 0/1, Attack_type). An unordered IP pair whose
         packets are >= --pure attack packets labels its flows with the file's attack type; a pair
         with <= 1 - --pure attack packets labels them 'normal'; mixed pairs are dropped. Every
         packet in the authors' attack CSVs is labelled attack, so a flow whose pair is absent from
         the CSV is still attack (counted as attack_not_in_csv in the report). Non-IP flows cannot be labelled and are dropped.
         The per-attack CSVs label whole captures (background included), so attack-capture flows to
         multicast / broadcast addresses, or whose (src IP, dst IP, dst port, proto) also occurs in
         the normal captures, or that a testbed host opens to a public IPv4 address (the devices'
         own NTP / HTTPS / DNS traffic), are dropped as background before the pair rule. Normal pcaps are processed first.
  4. edge_flows_<n>.csv per pcap + label_report.csv (counts per file and rule)

Usage (Colab):
    python scripts/edge_zeek_flows.py --raw "<Drive>/Edge-IIoTset dataset" --out "<Drive>/edgeiiot/flows" \
        --work /content/zeek_work
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ZEEK = "/opt/zeek/bin/zeek"

CONN = {"ts": "ts", "uid": "uid", "id.orig_h": "src_ip", "id.orig_p": "src_port", "id.resp_h": "dst_ip",
        "id.resp_p": "dst_port", "proto": "proto", "service": "service", "duration": "duration",
        "orig_bytes": "src_bytes", "resp_bytes": "dst_bytes", "conn_state": "conn_state",
        "missed_bytes": "missed_bytes", "orig_pkts": "src_pkts", "orig_ip_bytes": "src_ip_bytes",
        "resp_pkts": "dst_pkts", "resp_ip_bytes": "dst_ip_bytes"}
DNS = {"query": "dns_query", "qclass": "dns_qclass", "qtype": "dns_qtype", "rcode": "dns_rcode",
       "AA": "dns_AA", "RD": "dns_RD", "RA": "dns_RA", "rejected": "dns_rejected"}
SSL = {"version": "ssl_version", "cipher": "ssl_cipher", "resumed": "ssl_resumed",
       "established": "ssl_established", "subject": "ssl_subject", "issuer": "ssl_issuer"}
HTTP = {"trans_depth": "http_trans_depth", "method": "http_method", "uri": "http_uri",
        "referrer": "http_referrer", "version": "http_version", "request_body_len": "http_request_body_len",
        "response_body_len": "http_response_body_len", "status_code": "http_status_code",
        "user_agent": "http_user_agent", "orig_mime_types": "http_orig_mime_types",
        "resp_mime_types": "http_resp_mime_types"}
WEIRD = {"name": "weird_name", "addl": "weird_addl", "notice": "weird_notice"}

# Absent values as in TON_IoT's processed network CSVs (checked on the prepared TON_IoT data: numeric
# conn, dns and http fields are 0 when absent; text fields and http_trans_depth are '-')
ZERO_IF_ABSENT = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
                  "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode",
                  "http_request_body_len", "http_response_body_len", "http_status_code"]


def run_zeek(pcap: Path, wd: Path) -> tuple[Path, bool]:
    """-> (log folder, repaired). A pcap with a corrupt record (e.g. 'invalid packet capture
    length') is repaired with pcapfix into a local copy and read again."""
    wd.mkdir(parents=True, exist_ok=True)
    if (wd / "conn.log").exists():
        return wd, (wd / "repaired.pcap").exists()
    try:
        subprocess.run([ZEEK, "-C", "-r", str(pcap.resolve()), "LogAscii::use_json=T"], cwd=wd, check=True)
        return wd, False
    except subprocess.CalledProcessError:
        if not shutil.which("pcapfix"):
            raise
        for f in wd.glob("*.log"):
            f.unlink()
        fixed = wd / "repaired.pcap"
        subprocess.run(["pcapfix", "-o", str(fixed), str(pcap.resolve())], cwd=wd)  # exit code != 0 when it fixed something
        if not fixed.exists():
            raise
        print("    repaired with pcapfix; reading the repaired copy", flush=True)
        subprocess.run([ZEEK, "-C", "-r", str(fixed), "LogAscii::use_json=T"], cwd=wd, check=True)
        return wd, True


CHUNK = 250_000  # conn records per chunk: the flood captures give millions of flows


def read_log(wd: Path, name: str, chunks: bool = False):
    f = wd / f"{name}.log"
    if not f.exists() or f.stat().st_size == 0:
        return iter(()) if chunks else pd.DataFrame()
    if chunks:
        return pd.read_json(f, lines=True, dtype=False, chunksize=CHUNK)
    parts = [ch.drop_duplicates("uid", keep="first") if "uid" in ch else ch
             for ch in pd.read_json(f, lines=True, dtype=False, chunksize=CHUNK)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _val(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, (list, tuple)):
        return ",".join(map(str, v)) if len(v) else "-"
    return str(v)


def _first(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    if df.empty or "uid" not in df:
        return pd.DataFrame(columns=["uid"] + list(cols.values()))
    df = df.sort_values("ts", kind="stable").drop_duplicates("uid", keep="first")
    out = pd.DataFrame({"uid": df["uid"]})
    for k, v in cols.items():
        out[v] = df[k].map(_val) if k in df else "-"
    return out


def zeek_flows(wd: Path):
    """Yield conn chunks joined with the first dns / http / ssl / weird record of each uid."""
    side = [(_first(read_log(wd, name), cols)) for name, cols in
            [("dns", DNS), ("http", HTTP), ("ssl", SSL), ("weird", WEIRD)]]
    for conn in read_log(wd, "conn", chunks=True):
        f = pd.DataFrame({v: (conn[k].map(_val) if k in conn else "-") for k, v in CONN.items()})
        f["ts"] = conn["ts"].astype(float).to_numpy()
        for t in side:
            f = f.merge(t, on="uid", how="left")
        f = f.fillna("-")
        for c in ZERO_IF_ABSENT:
            f[c] = f[c].replace("-", "0")
        yield f


RULE = "capture-v4"  # labelling rule; attack pcaps labelled under another rule are redone
# capture-v3 files are upgraded in place (v4 only drops more background), no new Zeek run


def outbound_internet(f: pd.DataFrame) -> np.ndarray:
    """A testbed host opening a flow to a public IPv4 address (its own NTP / HTTPS / DNS traffic).
    No Edge-IIoTset attack has that shape: the attacker (local) opens the attack flows, the floods
    arrive from spoofed public sources, and callbacks go to the local attacker."""
    def priv(ip):
        try:
            a = ipaddress.ip_address(str(ip))
        except ValueError:
            return True
        return a.is_private or a.is_multicast or a.is_link_local or a.is_reserved or a.is_unspecified
    src_priv = f.src_ip.map(priv).to_numpy()
    dst_pub = ~f.dst_ip.map(priv).to_numpy()
    v4 = ~f.dst_ip.astype(str).str.contains(":").to_numpy()
    return src_priv & dst_pub & v4


def tuple_key(f: pd.DataFrame) -> np.ndarray:
    """Directed (src IP, dst IP, dst port, proto): how a flow of the normal captures looks."""
    return (f.src_ip.astype(str) + "|" + f.dst_ip.astype(str) + "|" + f.dst_port.astype(str) + "|"
            + f.proto.astype(str)).to_numpy()


def pair_key(f: pd.DataFrame) -> np.ndarray:
    a, b = f.src_ip.astype(str), f.dst_ip.astype(str)
    return np.where(a < b, a + "|" + b, b + "|" + a)


def is_group_addr(ip: str) -> bool:
    """IPv4 multicast / broadcast, IPv6 multicast / link-local: never a single attacked host."""
    ip = str(ip)
    if ":" in ip:
        return ip.lower().startswith(("ff", "fe80"))
    try:
        o = [int(x) for x in ip.split(".")]
    except ValueError:
        return True
    return 224 <= o[0] <= 239 or ip == "255.255.255.255" or o[-1] == 255


def name_key(stem: str) -> str:
    """'DDoS HTTP Flood Attacks' / 'DDoS_HTTP_Flood_attack' -> 'ddos_http_flood'."""
    k = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    return re.sub(r"_?attacks?$", "", k)


def attack_name(pcap: Path) -> str:
    return name_key(pcap.stem)


def find_label_csv(pcap: Path, raw: Path) -> Path:
    """The attack's per-packet CSV: same name up to case, spaces/underscores and 'attack(s)'."""
    exact = pcap.with_suffix(".csv")
    if exact.exists():
        return exact
    key = name_key(pcap.stem)
    cands = [c for c in raw.rglob("*.csv") if name_key(c.stem) == key and "edge_flows" not in c.name]
    if len(cands) == 1:
        return cands[0]
    # e.g. 'MITM (ARP spoofing + DNS) Attack' -> 'mitm_arp_spoofing_dns' starts with 'mitm'
    pre = [c for c in raw.rglob("*.csv") if "edge_flows" not in c.name and "attack" in c.stem.lower()
           and key.startswith(name_key(c.stem) + "_")]
    if not cands and len(pre) == 1:
        return pre[0]
    found = sorted(c.name for c in raw.rglob("*.csv") if "attack" in str(c).lower())
    raise SystemExit(f"label CSV for {pcap.name}: {len(cands)} candidates {[c.name for c in cands]}; "
                     f"attack CSVs under RAW: {found}")


def pair_labels(csv: Path, pure: float) -> tuple[dict, dict]:
    """{frozenset(ip_a, ip_b): label or None (mixed)}, {attack_type value counts}."""
    use = ["ip.src_host", "ip.dst_host", "Attack_label", "Attack_type"]
    acc, types = {}, {}
    for ch in pd.read_csv(csv, usecols=lambda c: c.strip() in use, dtype=str, chunksize=500_000,
                          low_memory=False):
        ch.columns = [c.strip() for c in ch.columns]
        ch = ch.dropna(subset=["ip.src_host", "ip.dst_host"])
        ch = ch[(ch["ip.src_host"] != "0") & (ch["ip.dst_host"] != "0")]
        lab = pd.to_numeric(ch["Attack_label"], errors="coerce").fillna(0).astype(int)
        for t, n in ch.loc[lab == 1, "Attack_type"].value_counts().items():
            types[t] = types.get(t, 0) + int(n)
        a, b = ch["ip.src_host"].str.strip(), ch["ip.dst_host"].str.strip()
        key = np.where(a < b, a + "|" + b, b + "|" + a)
        g = pd.DataFrame({"k": key, "l": lab}).groupby("k").l.agg(["sum", "count"])
        for k, r in g.iterrows():
            s, n = acc.get(k, (0, 0))
            acc[k] = (s + int(r["sum"]), n + int(r["count"]))
    out = {}
    for k, (s, n) in acc.items():
        share = s / n
        out[k] = "attack" if share >= pure else ("normal" if share <= 1 - pure else None)
    return out, types


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder holding 'Normal traffic' and 'Attack traffic'")
    ap.add_argument("--out", required=True, help="output folder for edge_flows_<n>.csv")
    ap.add_argument("--work", default="/content/zeek_work", help="scratch folder for Zeek logs")
    ap.add_argument("--pure", type=float, default=0.99, help="share of attack packets for a pure pair")
    ap.add_argument("--only", nargs="*", default=[], help="process only pcaps whose name contains one of these")
    a = ap.parse_args()
    raw, out, work = Path(a.raw), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    pcaps = sorted(raw.rglob("*.pcap")) + sorted(raw.rglob("*.pcapng"))
    pcaps = [p for p in pcaps if not a.only or any(s.lower() in p.name.lower() for s in a.only)]
    if not pcaps:
        raise SystemExit(f"no pcaps under {raw}")
    is_attack = lambda p: "attack" in str(p.parent).lower() or p.stem.lower().endswith("_attack")
    pcaps = [p for p in pcaps if not is_attack(p)] + [p for p in pcaps if is_attack(p)]  # normal first
    print(f"{len(pcaps)} pcaps: {sum(map(is_attack, pcaps))} attack, {sum(not is_attack(p) for p in pcaps)} normal")
    rep_path = out / "label_report.csv"
    rep = pd.read_csv(rep_path) if rep_path.exists() else pd.DataFrame()
    done = dict(zip(rep["pcap"], rep["file"])) if "file" in rep else {}
    rule = dict(zip(rep["pcap"], rep["rule"])) if "rule" in rep else {}
    normal_tuples: set = set()
    for i, p in enumerate(pcaps, 1):
        rel, dst = str(p.relative_to(raw)), out / f"edge_flows_{i}.csv"
        if (is_attack(p) and rule.get(rel) == "capture-v3" and isinstance(done.get(rel), str)
                and (out / done[rel]).exists()):
            fp = out / done[rel]
            g = pd.read_csv(fp, dtype=str, keep_default_na=False)
            drop = outbound_internet(g) & (g["label"].to_numpy() == "1")
            g[~drop].to_csv(fp, index=False)
            j = rep.index[rep.pcap == rel][0]
            rep.loc[j, "attack"] = rep.loc[j, "attack"] - int(drop.sum())
            rep.loc[j, "dropped_background"] = rep.loc[j, "dropped_background"] + int(drop.sum())
            rep.loc[j, "dropped_outbound_internet"] = int(drop.sum())
            rep.loc[j, "rule"] = RULE
            rep.to_csv(rep_path, index=False)
            rule[rel] = RULE
            print(f"[{i}/{len(pcaps)}] {p.name}: upgraded to {RULE}, {int(drop.sum())} outbound Internet flows dropped")
        current = not is_attack(p) or rule.get(rel) == RULE
        if rel in done and isinstance(done[rel], str) and (out / done[rel]).exists() and current:
            print(f"[{i}/{len(pcaps)}] {p.name}: done")
            if not is_attack(p):
                for f in pd.read_csv(out / done[rel], dtype=str, chunksize=CHUNK,
                                     usecols=["src_ip", "dst_ip", "dst_port", "proto"]):
                    normal_tuples |= set(tuple_key(f))
            continue
        if dst.exists():
            if done.get(rel) == dst.name:
                dst.unlink()  # labelled under an older rule: redo
                print(f"[{i}/{len(pcaps)}] {p.name}: older labelling rule, redoing")
            else:
                raise SystemExit(f"{dst.name} exists but is not {rel} in label_report.csv: delete {out} and rerun")
        print(f"[{i}/{len(pcaps)}] {p.name} ({p.stat().st_size / 1e6:.0f} MB) zeek ...", flush=True)
        r = {"pcap": rel, "file": dst.name, "rule": RULE}
        try:
            wd, repaired = run_zeek(p, work / p.stem)
            if repaired:
                r["repaired"] = "pcapfix"
        except subprocess.CalledProcessError as e:
            r["error"] = f"zeek failed ({e.returncode})"
            print("    ZEEK FAILED; skipped (rerun to retry)", flush=True)
            rep = pd.concat([rep[rep.pcap != rel] if "pcap" in rep else rep, pd.DataFrame([r])],
                            ignore_index=True)
            rep.to_csv(rep_path, index=False)
            continue
        if is_attack(p):
            csv = find_label_csv(p, raw)
            r["label_csv"] = str(csv.relative_to(raw))
            print(f"    labels from {r['label_csv']}", flush=True)
            if not normal_tuples:
                raise SystemExit("no normal flows yet: the Normal traffic pcaps must be processed first")
            lab, types = pair_labels(csv, a.pure)
            r["csv_attack_types"] = json.dumps(types)
        cnt = dict(flows_zeek=0, normal=0, attack=0, dropped_background=0, dropped_mixed=0,
                   attack_not_in_csv=0)
        top, topbg, topun = pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
        part = dst.with_suffix(".part")
        part.unlink(missing_ok=True)
        for k, f in enumerate(zeek_flows(wd)):
            cnt["flows_zeek"] += len(f)
            key = pair_key(f)
            if not is_attack(p):
                normal_tuples |= set(tuple_key(f))
                f["type"], f["label"] = "normal", "0"
                cnt["normal"] += len(f)
            else:
                # background: multicast / broadcast destinations, and flows whose (src, dst, dst port,
                # proto) also occurs in the normal captures (the per-attack CSVs label whole captures,
                # background included); same rule as the CIC IoT-DIAD clean variant
                bg = (f.dst_ip.map(is_group_addr).to_numpy() | pd.Series(tuple_key(f)).isin(normal_tuples).to_numpy()
                      | outbound_internet(f))
                m = pd.Series(key).map(lambda x: lab.get(x, "unmatched")).to_numpy(dtype=object)
                # the authors' CSVs label every packet of an attack capture as attack (inventory):
                # a non-background flow is attack; the CSV only overrides when it marks the pair normal
                # (<= 1 - pure) or mixed. Pairs absent from the CSV are counted, not dropped.
                pl = np.where(m == "normal", "normal", "attack").astype(object)
                pl[np.array([x is None for x in m], bool)] = None
                pl[bg] = "background"
                att = pl == "attack"
                un = att & (m == "unmatched")
                topun = topun.add((f.src_ip + ">" + f.dst_ip + ":" + f.dst_port + "/" + f.proto)[un].value_counts(),
                                  fill_value=0)
                cnt["attack_not_in_csv"] += int(un.sum())
                vc = (f.src_ip + ">" + f.dst_ip + ":" + f.dst_port + "/" + f.proto)[att].value_counts()
                top = top.add(vc, fill_value=0)
                topbg = topbg.add((f.src_ip + ">" + f.dst_ip + ":" + f.dst_port + "/" + f.proto)[bg].value_counts(),
                                  fill_value=0)
                cnt["normal"] += int((pl == "normal").sum()); cnt["attack"] += int(att.sum())
                cnt["dropped_background"] += int((pl == "background").sum())
                cnt["dropped_mixed"] += int(sum(x is None for x in pl))
                keep = np.array([x in ("normal", "attack") for x in pl], bool)
                f = f[keep].copy()
                f["type"] = np.where(pl[keep] == "attack", attack_name(csv), "normal")
                f["label"] = np.where(pl[keep] == "attack", "1", "0")
            f["pcap"] = p.stem
            f.to_csv(part, mode="a", header=(k == 0), index=False)
        part.rename(dst)
        shutil.rmtree(wd, ignore_errors=True)  # Zeek logs of a finished pcap are no longer needed
        if not is_attack(p):
            cnt.update(dropped_background=None, dropped_mixed=None, attack_not_in_csv=None)
        else:
            r["top_attack_flows"] = json.dumps(top.sort_values(ascending=False).head(6).astype(int).to_dict())
            r["top_not_in_csv_flows"] = json.dumps(topun.sort_values(ascending=False).head(6).astype(int).to_dict())
            r["csv_pairs_sample"] = json.dumps(sorted(lab)[:6])
            r["top_background_flows"] = json.dumps(topbg.sort_values(ascending=False).head(6).astype(int).to_dict())
        r.update({k: v for k, v in cnt.items() if v is not None})
        rep = pd.concat([rep[rep.pcap != rel] if "pcap" in rep else rep, pd.DataFrame([r])],
                        ignore_index=True)
        rep.to_csv(rep_path, index=False)
        print("   ", {k: v for k, v in r.items() if k not in ("csv_attack_types", "top_attack_flows", "top_background_flows", "top_not_in_csv_flows", "csv_pairs_sample")}, flush=True)
    print(rep.drop(columns=[c for c in ("csv_attack_types", "top_attack_flows", "top_background_flows", "top_not_in_csv_flows", "csv_pairs_sample") if c in rep]).to_string())


if __name__ == "__main__":
    main()
