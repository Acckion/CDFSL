"""Independently recompute selected crossed counts using SQL window ranking."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    start = time.monotonic()
    result = json.loads((ROOT / "experiments/results/paco_coverage_20261015.json").read_text())
    assert result["status"] == "annotation_gate_passed"
    cfg, selected = result["config"], result["selected"]
    g, h = selected["group_pair"]
    left, right = selected["values"]
    summaries = {}
    with zipfile.ZipFile(ROOT / "datasets/raw/PACO-LVIS/paco_lvis_v1.zip") as archive:
        for record in result["annotation_members"]:
            raw = archive.read(record["member"])
            assert hashlib.sha256(raw).hexdigest() == record["sha256"]
            data = json.loads(raw)
            del raw
            cats = {int(k) for k in result["categories"]}
            db = sqlite3.connect(":memory:")
            db.execute("create table obj(ann integer, image integer, cat integer, cell integer, ord text)")
            records = []
            for a in data["annotations"]:
                if a["category_id"] not in cats:
                    continue
                if a.get("unknown_" + g, 1) != 0 or a.get("unknown_" + h, 1) != 0:
                    continue
                ids = set(a.get("attribute_ids", []))
                gv = ids.intersection(data["attr_type_to_attr_idxs"][g])
                hv = ids.intersection(data["attr_type_to_attr_idxs"][h])
                if len(gv) != 1 or len(hv) != 1:
                    continue
                x, y = next(iter(gv)), next(iter(hv))
                if x not in left or y not in right:
                    continue
                order = hashlib.sha256(f'{cfg["seed"]}/{record["split"]}/{a["image_id"]}/{a["id"]}'.encode()).hexdigest()
                records.append((a["id"], a["image_id"], a["category_id"], left.index(x)*2 + right.index(y), order))
            db.executemany("insert into obj values(?,?,?,?,?)", records)
            query = "select ann,image,cat,cell from (select *,row_number() over (partition by image order by ord) as rank from obj) where rank=1"
            unique = list(db.execute(query))
            table = Counter((r[2], r[3]) for r in unique)
            balanced = {str(c): min(table[c, i] for i in range(4)) for c in cats if all(table[c, i] for i in range(4))}
            expected = selected["per_split"][record["split"]]
            assert balanced == expected["balanced_per_category_capacity"]
            assert [sum(table[c, i] for c in cats) for i in range(4)] == expected["cell_image_counts"]
            stored = json.loads((ROOT / result["run_directory"] / (record["split"] + "_selected_object_pool.json")).read_text())
            assert {r[0] for r in unique} == {r["annotation_id"] for r in stored}
            assert len(unique) == len({r[1] for r in unique})
            summaries[record["split"]] = {"raw_candidate_objects": len(records), "independent_original_images": len(unique),
                                        "balanced_per_cell": sum(balanced.values()), "sql_count_and_selected_ids_match": True}
            db.close()
            del data
    out = {"status": "passed", "method": "independent raw-annotation filtering plus SQLite ROW_NUMBER and category-cell counts",
           "splits": summaries, "elapsed_seconds": time.monotonic() - start}
    (ROOT / result["run_directory"] / "independent_selection_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
