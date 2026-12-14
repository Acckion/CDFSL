"""Fixed anonymous-label prompts and deterministic support-only readouts."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

CODES="ABCDE"
INSTRUCTION=("The class codes A, B, C, D, E are arbitrary names for five visual categories. "
             "Images with the same code belong to the same category. Infer the query image's class "
             "from the reference images. Reply with exactly one capital letter: A, B, C, D, or E. "
             "Do not add any other text.")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def geometry(path):
    with Image.open(path) as source:
        rgb=source.convert("RGB")
        return rgb.resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))


def messages(context,query):
    # context is a list of (PIL image, arbitrary code), without filenames/classes.
    content=[dict(type="text",text=INSTRUCTION+"\n")]
    for i,(image,code) in enumerate(context):
        assert code in CODES and image.size==(224,224)
        content.extend([dict(type="text",text=f"Reference {i+1:02d}:\n"),dict(type="image",image=image),
                        dict(type="text",text=f"\nClass code: {code}\n")])
    content.extend([dict(type="text",text="Query image (class code not given):\n"),dict(type="image",image=query),
                    dict(type="text",text="\nIts class code is:")])
    return [dict(role="user",content=content)]


def probability(logits,ids,mapping):
    logits=np.asarray(logits,np.float64);values=logits[ids]
    exp=np.exp(values-values.max());p=exp/exp.sum()
    total=float(np.exp(values-logits.max()).sum()/np.exp(logits-logits.max()).sum())
    canonical=p[np.asarray(mapping)]
    return canonical,total


def ridge_reference(features):
    features=np.asarray(features,np.float64)
    support=np.array([c*5+s for c in range(5) for s in range(4)]);audit=np.arange(4,25,5)
    x=features[support];q=features[audit];mean=x.mean(0);x=x-mean;q=q-mean
    labels=np.repeat(np.arange(5),4);y=np.eye(5)[labels]
    coefficient=np.linalg.solve(x@x.T+np.eye(20),y-y.mean(0))
    return (q@x.T)@coefficient+y.mean(0)


def gates(records,cfg,binding_only=False):
    identity=[r for r in records if r["kind"]=="identity"]
    pairs={}
    for r in identity:pairs.setdefault(r["case_id"],[]).append(r)
    assert len(identity)==16 and len(pairs)==8 and all(len(v)==2 for v in pairs.values())
    correct=sum(all(r["canonical_prediction"]==r["true_class"] for r in pair) for pair in pairs.values())
    binding_pass=correct>=7
    result=dict(binding_pairs_both_correct=correct,binding_pairs=8,binding_gate_met=binding_pass,
                label_renaming_consistency=sum(pair[0]["canonical_prediction"]==pair[1]["canonical_prediction"] for pair in pairs.values())/8)
    if binding_only:return result
    held=[r for r in records if r["kind"]=="heldout"]
    if not binding_pass:
        assert not held;result.update(continue_gate_met=False,decision="Stop fixed native multiimage capability candidate at identity binding.")
        return result
    assert len(held)==40
    per=[]
    for task in cfg["datasets"]:
        cases={}
        for r in held:
            if r["dataset"]==task:cases.setdefault(r["case_id"],[]).append(r)
        assert len(cases)==5 and all(len(v)==2 for v in cases.values())
        for case,pair in cases.items():
            pred=int(np.mean([r["canonical_probabilities"] for r in pair],axis=0).argmax())
            per.append(dict(case_id=case,dataset=task,truth=pair[0]["true_class"],prediction=pred,
                            ridge_prediction=pair[0]["ridge_prediction"],renaming_consistent=pair[0]["canonical_prediction"]==pair[1]["canonical_prediction"]))
    by={d:dict(model_accuracy_pp=100*np.mean([p["prediction"]==p["truth"] for p in per if p["dataset"]==d]),
               frozen4shot_ridge_accuracy_pp=100*np.mean([p["ridge_prediction"]==p["truth"] for p in per if p["dataset"]==d])) for d in cfg["datasets"]}
    delta=[v["model_accuracy_pp"]-v["frozen4shot_ridge_accuracy_pp"] for v in by.values()]
    consistency=float(np.mean([r["renaming_consistent"] for r in per]));threshold=cfg["heldout"]["gates"]
    tests=dict(macro_advantage=np.mean(delta)>=threshold["macro_advantage_over_frozen4shot_ridge_min_pp"],
               positive_domains=sum(v>0 for v in delta)>=threshold["minimum_positive_domains"],
               worst_domain=min(delta)>=threshold["worst_domain_delta_min_pp"],
               minimum_domain_accuracy=min(v["model_accuracy_pp"] for v in by.values())>=threshold["minimum_accuracy_each_domain_pp"],
               label_renaming=consistency>=threshold["canonical_argmax_label_renaming_consistency_min"])
    result.update(by_dataset=by,macro_delta_pp=float(np.mean(delta)),heldout_renaming_consistency=consistency,
                  heldout_gates={k:bool(v) for k,v in tests.items()},per_heldout_case=per,continue_gate_met=all(tests.values()),
                  decision="Fixed support-only capability gate passed; still no original-query or CLIP-method improvement claim." if all(tests.values()) else "Stop fixed native multiimage candidate: heldout-transfer gate failed.")
    return result
