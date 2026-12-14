"""Nested support-label unit selection with an untouched outer image fold."""
import itertools
import torch
from content_exchange import unit, fit_dictionary, assign, candidates

METHODS=('Global4','Fisher1','RandomTop3','RandomAll','Top3Mean','AllMean','Validation1')


def split_ids(fold):
    held=torch.arange(5)*5+fold
    validation=torch.arange(5)*5+(fold+1)%5
    discovery=torch.tensor([c*5+j for c in range(5) for j in range(5)
                            if j not in (fold,(fold+1)%5)])
    return discovery,validation,held


def pool(tokens, assignments, k=12):
    features=torch.zeros(len(tokens),k,tokens.shape[-1])
    present=torch.zeros(len(tokens),k,dtype=torch.bool)
    for i in range(len(tokens)):
        for c in range(k):
            chosen=tokens[i][assignments[i]==c]
            if len(chosen)>=4:
                features[i,c]=unit(chosen.mean(0));present[i,c]=True
    return features,present


def validation_choice(top, features, present, prototypes, a, b):
    options=[]
    for rank,(c,_) in enumerate(top):
        if not (present[a,c] and present[b,c]): continue
        margin=features[[a,b],c] @ (prototypes[a,c]-prototypes[b,c])
        oriented=torch.tensor([margin[0],-margin[1]])
        correct=float((oriented>0).float().sum()+.5*(oriented==0).float().sum())
        options.append((correct,float(oriented.min()),float(oriented.mean()),-rank,c))
    if not options: return None,None
    best=max(options)
    return best[-1],{'candidate_scores':[{'unit':x[-1],'pair_correct_fraction':x[0]/2,
                                         'worst_oriented_margin':x[1],'mean_oriented_margin':x[2],
                                         'discovery_rank':-x[3]} for x in options],
                     'validation_pair_correct_fraction':best[0]/2,
                     'validation_worst_oriented_margin':best[1],
                     'validation_mean_oriented_margin':best[2]}


def vote_scores(margins, global_scores):
    scores=torch.zeros(len(global_scores),5)
    for (a,b),margin in margins.items():
        scores[:,a]+=(margin>0).float()+.5*(margin==0).float()
        scores[:,b]+=(margin<0).float()+.5*(margin==0).float()
    # Lexicographic tie-break only, never a weighted score fusion.
    winners=scores==scores.max(-1,keepdim=True).values
    pred=global_scores.masked_fill(~winners,-torch.inf).argmax(-1)
    return scores,pred


def fold_predict(tokens, image_features, query_tokens, query_features, fold, eid, retain_readouts=False):
    discovery,validation,held=split_ids(fold)
    discovery_labels=torch.arange(5).repeat_interleave(3)
    centers=fit_dictionary(tokens[discovery],seed=1729+eid*5+fold)
    da=assign(tokens[discovery],centers)
    ds,dp=pool(tokens[discovery],da)
    prototypes=unit(torch.stack([ds[discovery_labels==c].mean(0) for c in range(5)]))
    vs,vp=pool(tokens[validation],assign(tokens[validation],centers))
    combined=torch.cat([tokens[held],query_tokens])
    fs,fp=pool(combined,assign(combined,centers))
    all_train=torch.cat([discovery,validation]); all_labels=all_train//5
    global_prototypes=unit(torch.stack([image_features[all_train][all_labels==c].mean(0) for c in range(5)]))
    global_scores=torch.cat([image_features[held],query_features]) @ global_prototypes.T
    margins={m:{} for m in METHODS};choices=[];coverage={m:0 for m in METHODS}
    for a,b in itertools.combinations(range(5),2):
        top,eligible=candidates(tokens[discovery],da,discovery_labels,a,b)
        top_ids=[c for c,_ in top];all_ids=[c for c,_ in eligible]
        gen=torch.Generator().manual_seed(1729+eid*10000+fold*100+a*5+b)
        random_top=top_ids[int(torch.randint(len(top_ids),(1,),generator=gen))] if top_ids else None
        random_all=all_ids[int(torch.randint(len(all_ids),(1,),generator=gen))] if all_ids else None
        selected,validation_result=validation_choice(top,vs,vp,prototypes,a,b)
        selections={'Global4':[],'Fisher1':top_ids[:1],'RandomTop3':[] if random_top is None else [random_top],
                    'RandomAll':[] if random_all is None else [random_all],'Top3Mean':top_ids,
                    'AllMean':all_ids,'Validation1':[] if selected is None else [selected]}
        row={'fold':fold,'pair':[a,b],'top_candidates':top,'eligible_units':all_ids,
             'selected_unit':selected,'validation':validation_result,'methods':{}}
        for method,units in selections.items():
            fallback=global_scores[:,a]-global_scores[:,b]
            if units:
                local=(fs[:,units]*(prototypes[a,units]-prototypes[b,units])[None]).sum(-1)
                available=fp[:,units]
                count=available.sum(-1)
                margin=(local*available).sum(-1)/count.clamp_min(1)
                margin=torch.where(count>0,margin,fallback)
                coverage[method]+=int((count>0).sum())
                outer_used=available[:5].any(-1).tolist()
            else:
                margin=fallback;outer_used=[False]*5
            margins[method][(a,b)]=margin
            row['methods'][method]={'units':units,'outer_margins':margin[:5].tolist(),
                                    'outer_local_used':outer_used,
                                    'outer_pair_correct':int(margin[a]>0)+int(margin[b]<0)}
        choices.append(row)
    results={}
    for method in METHODS:
        votes,pred=vote_scores(margins[method],global_scores)
        results[method]={'outer_predictions':pred[:5].tolist(),'query_votes':votes[5:],
                         'query_global_scores':global_scores[5:],
                         'outer_accuracy':float((pred[:5]==torch.arange(5)).float().mean()*100),
                         'local_pair_readouts':coverage[method]}
        if retain_readouts:
            results[method]['all_votes']=votes
            results[method]['all_global_scores']=global_scores
    return {'discovery_ids':discovery.tolist(),'validation_ids':validation.tolist(),
            'outer_ids':held.tolist(),'choices':choices,'methods':results}


def diagnose(tokens, image_features, query_tokens, query_features, eid, smoke=False):
    tokens,image_features,query_tokens,query_features=[x.float().cpu() for x in [tokens,image_features,query_tokens,query_features]]
    folds=[fold_predict(tokens,image_features,query_tokens,query_features,f,eid) for f in range(1 if smoke else 5)]
    labels=torch.arange(5).repeat_interleave(len(query_tokens)//5)
    evaluations={}
    for method in METHODS:
        votes=torch.stack([f['methods'][method]['query_votes'] for f in folds]).mean(0)
        globals_=torch.stack([f['methods'][method]['query_global_scores'] for f in folds]).mean(0)
        winners=votes==votes.max(-1,keepdim=True).values
        pred=globals_.masked_fill(~winners,-torch.inf).argmax(-1)
        outer=[p for f in folds for p in f['methods'][method]['outer_predictions']]
        target=torch.arange(5).repeat(len(folds)).tolist()
        evaluations[method]={'outer_accuracy':100*sum(a==b for a,b in zip(outer,target))/len(target),
                             'outer_predictions':outer,'query_accuracy':float((pred==labels).float().mean()*100),
                             'query_predictions':pred.tolist()}
        for f in folds:
            del f['methods'][method]['query_votes'],f['methods'][method]['query_global_scores']
    full_prototypes=unit(image_features.reshape(5,5,-1).mean(1))
    full_pred=(query_features @ full_prototypes.T).argmax(-1)
    evaluations['Global5_reference']={'query_accuracy':float((full_pred==labels).float().mean()*100),
                                      'query_predictions':full_pred.tolist()}
    return {'folds':folds,'evaluation':evaluations}


def summarize(records):
    import compare_adaptation as base
    output={'conditions':[],'ci_definition':'1.96 * population episode std / sqrt(N); folds and queries correlated within episodes'}
    for dataset in base.DATASETS.values():
        rows=[r for r in records if r['dataset']==dataset]
        if not rows: continue
        methods={}
        for method in rows[0]['evaluation']:
            methods[method]={}
            for metric in ['outer_accuracy','query_accuracy']:
                if metric in rows[0]['evaluation'][method]:
                    methods[method][metric]=base.mean_ci([r['evaluation'][method][metric] for r in rows])
        differences={}
        for other in ['Global4','Fisher1','RandomTop3','RandomAll','Top3Mean','AllMean']:
            differences[other]={metric:base.mean_ci([r['evaluation']['Validation1'][metric]-r['evaluation'][other][metric] for r in rows])
                                for metric in ['outer_accuracy','query_accuracy']}
        differences['Global5_reference']={'query_accuracy':base.mean_ci([r['evaluation']['Validation1']['query_accuracy']-r['evaluation']['Global5_reference']['query_accuracy'] for r in rows])}
        choices=[c for r in rows for f in r['folds'] for c in f['choices']]
        chosen=[c for c in choices if c['selected_unit'] is not None]
        validation_accuracy=sum(c['validation']['validation_pair_correct_fraction'] for c in chosen)/len(chosen)*100 if chosen else None
        pair_correct=sum(c['methods']['Validation1']['outer_pair_correct'] for c in chosen)
        used=sum(c['methods']['Validation1']['outer_local_used'][i] for c in chosen for i in c['pair'])
        output['conditions'].append({'dataset':dataset,'episodes':len(rows),'methods':methods,
                                     'Validation1_minus_controls_pp':differences,
                                     'pair_selection_attempts':len(choices),'pair_selections_with_validation':len(chosen),
                                     'selected_validation_pair_accuracy_pct':validation_accuracy,
                                     'selected_outer_pair_accuracy_pct_including_fallback':100*pair_correct/(2*len(chosen)) if chosen else None,
                                     'outer_pair_local_readouts':used,'outer_pair_possible_readouts':2*len(chosen)})
    return output
