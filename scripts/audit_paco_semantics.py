"""Reproduce object-plain/part-text evidence without evaluating query labels."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = json.loads((ROOT / "experiments/configs/paco_switch_execution.json").read_text())
    objects = json.loads((ROOT / cfg["objects"]).read_text())
    selected = {r["annotation_id"]: r for r in objects.values() if r["split"] == "train" and r["attribute_targets"][0] == 0}
    with zipfile.ZipFile(ROOT / "datasets/raw/PACO-LVIS/paco_lvis_v1.zip") as z:
        data = json.loads(z.read("paco_lvis_v1_train.json"))
    cats = {x["id"]: x["name"] for x in data["categories"]}
    attrs = {x["id"]: x["name"] for x in data["attributes"]}
    objects_by_id = {a["id"]: a for a in data["annotations"] if a["id"] in selected}
    assert len(objects_by_id) == len(selected) == 300
    assert all(30 in a["attribute_ids"] and 40 not in a["attribute_ids"] for a in objects_by_id.values())
    linked = {}
    for a in data["annotations"]:
        if a.get("obj_ann_id") in selected and 40 in a.get("attribute_ids", []):
            linked.setdefault(a["obj_ann_id"], []).append({"part_category": cats[a["category_id"]], "part_annotation_id": a["id"],
                "attributes": [attrs[i] for i in a["attribute_ids"]]})
    examples = [{"object_annotation_id": i, "object_category": cats[selected[i]["category_id"]],
                 "object_pattern": "plain", "linked_parts_with_text": p} for i, p in linked.items()]
    stored = json.loads((ROOT / cfg["panel_directory"] / "semantic_label_audit.json").read_text())
    assert examples == stored["examples"] and len(examples) == stored["objects_with_plain_at_object_level_and_text_at_linked_part_level"] == 6
    result = {"status": "passed", "selected_plain_training_objects": len(selected), "linked_part_text_cases_reproduced": len(examples),
              "training_annotations_only": True, "not_an_annotation_error_rate": True,
              "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT / cfg["panel_directory"] / "semantic_label_independent_check.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
