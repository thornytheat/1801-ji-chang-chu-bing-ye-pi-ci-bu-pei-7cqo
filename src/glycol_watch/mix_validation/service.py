from collections import defaultdict
from statistics import mean, median
from .calibration import deice_calibrate, deice_residual_radius
from .contracts import deice_Validation
from ..refill_fit.service import deice_paired


def deice_underestimate_gate(candidate, incumbent, rows, min_support=4, tolerance=1e-9):
    if min_support<1:
        raise ValueError('分区留出支持数须为正')
    if tolerance<0:
        raise ValueError('低估容差不能为负')
    if incumbent is None:
        return {'adopt':True,'reason':'NO_INCUMBENT','held':[],'areas':[],
                'min_support':min_support,'tolerance':tolerance}
    # 同一批足量留出单上对比新旧权重：某区持续低估且加重则沿用旧模型
    deice_confirmed = tuple(row for row in rows if row.target is not None and not row.censored)
    deice_new = {row.reference:deice_score for deice_score,row in deice_paired(candidate,deice_confirmed)}
    deice_old = {row.reference:deice_score for deice_score,row in deice_paired(incumbent,deice_confirmed)}
    deice_lanes = defaultdict(list)
    for row in deice_confirmed:
        deice_lanes[row.area].append((row.target,deice_new[row.reference],deice_old[row.reference]))
    deice_areas = []
    deice_held = []
    for deice_district in sorted(deice_lanes):
        deice_group = deice_lanes[deice_district]
        deice_entry = {'area':deice_district,'support':len(deice_group)}
        if len(deice_group)<min_support:
            deice_areas.append({**deice_entry,'verdict':'LOW_SUPPORT'})
            continue
        deice_targets,deice_new_scores,deice_old_scores = zip(*deice_group)
        deice_new_bias = mean(deice_actual-deice_score for deice_actual,deice_score in zip(deice_targets,deice_new_scores))
        deice_old_bias = mean(deice_actual-deice_score for deice_actual,deice_score in zip(deice_targets,deice_old_scores))
        deice_new_short = mean(max(deice_actual-deice_score,0.) for deice_actual,deice_score in zip(deice_targets,deice_new_scores))
        deice_old_short = mean(max(deice_actual-deice_score,0.) for deice_actual,deice_score in zip(deice_targets,deice_old_scores))
        deice_worsening = deice_new_bias>0 and deice_new_short>deice_old_short+tolerance
        deice_areas.append({**deice_entry,'verdict':'WORSENING' if deice_worsening else 'STABLE',
                            'candidate_bias':round(deice_new_bias,6),'incumbent_bias':round(deice_old_bias,6),
                            'candidate_shortfall':round(deice_new_short,6),'incumbent_shortfall':round(deice_old_short,6)})
        if deice_worsening:
            deice_held.append(deice_district)
    return {'adopt':not deice_held,'reason':'HELD_BACK' if deice_held else 'ADOPTED','held':deice_held,
            'areas':deice_areas,'min_support':min_support,'tolerance':tolerance}


def deice_benchmark(labels, classification):
    deice_settled = [deice_label for deice_label in labels if deice_label is not None]
    if not deice_settled:
        raise ValueError('参考线缺少成熟结果')
    return mean(deice_settled) if classification else median(deice_settled)


def deice_average_precision(points):
    deice_total = sum(deice_actual == 1 for _, deice_actual in points)
    if not deice_total:
        return None
    deice_buckets = defaultdict(list)
    for deice_estimate, deice_actual in points:
        deice_buckets[deice_estimate].append(deice_actual)
    deice_considered = deice_retrieved = 0
    deice_result = 0.0
    for deice_score in sorted(deice_buckets, reverse=True):
        deice_group = deice_buckets[deice_score]
        deice_hits = int(sum(deice_group))
        deice_retrieved += deice_hits
        deice_considered += len(deice_group)
        deice_result += deice_hits / deice_total * deice_retrieved / deice_considered
    return deice_result


def deice_evaluate(pairs, mapping, baseline, classification):
    deice_by_area = defaultdict(list)
    for raw, row in pairs:
        if row.target is None or row.censored:
            continue
        deice_estimate = mapping.apply(raw)
        low, high = mapping.band(raw)
        deice_by_area[row.area].append((deice_estimate, row.target, low <= row.target <= high))
    rows = [deice_record for deice_group in deice_by_area.values() for deice_record in deice_group]
    deice_loss = lambda guess, deice_actual: (guess-deice_actual)**2 if classification else abs(guess-deice_actual)
    deice_strata = tuple({'area': area, 'n': len(records), 'loss': round(mean(deice_loss(e, y) for e, y, _ in records), 6),
                    'covered': sum(deice_covered for _, _, deice_covered in records)} for area, records in sorted(deice_by_area.items()))
    return deice_Validation('Brier' if classification else 'MAE',
                      mean(deice_loss(deice_estimate, deice_actual) for deice_estimate, deice_actual, _ in rows) if rows else None,
                      mean(deice_loss(baseline, deice_actual) for _, deice_actual, _ in rows) if rows else None,
                      len(rows), sum(y == 1 for _, y, _ in rows) if classification else 0,
                      sum(deice_overlap for _, _, deice_overlap in rows),
                      deice_average_precision([(e,y) for e,y,_ in rows]) if classification else None, deice_strata)


def deice_audit_residuals(pairs,calibration):
    from statistics import median
    residuals = [(calibration.apply(deice_score)-row.target,row.area) for deice_score,row in pairs
                 if row.target is not None and not row.censored]
    if not residuals:
        return {'median':None,'bias':None,'coverage':None,'bands':[]}
    deice_buckets = []
    for area in sorted({name for _,name in residuals}):
        deice_signed = [deice_error for deice_error,name in residuals if name==area]
        deice_inside = sum(abs(deice_error)<=calibration.radius+1e-12 for deice_error in deice_signed)
        deice_buckets.append({'area':area,'observed':len(deice_signed),'bias':mean(deice_signed),
                        'covered':deice_inside,'overestimate':sum(deice_error>0 for deice_error in deice_signed),
                        'underestimate':sum(deice_error<0 for deice_error in deice_signed)})
    deice_global_error = [deice_error for deice_error,_ in residuals]
    return {'median':median(deice_global_error),'bias':mean(deice_global_error),'bands':deice_buckets,
            'coverage':sum(row['covered'] for row in deice_buckets)/len(deice_global_error)}


def deice_reliability_points(pairs,mapping):
    deice_effective = [(mapping.apply(deice_score),row.target) for deice_score,row in pairs if row.target is not None and not row.censored]
    if not mapping.classification:
        return []
    deice_bins = [[] for _ in range(5)]
    for deice_projection,deice_actual in deice_effective:
        deice_bins[min(4,int(deice_projection*5))].append((deice_projection,deice_actual))
    deice_reliability = []
    for deice_index,points in enumerate(deice_bins):
        if points:
            deice_avg_pred = mean(prediction for prediction,_ in points)
            deice_rate = mean(deice_actual for _,deice_actual in points)
        else:
            deice_avg_pred = deice_rate = None
        deice_reliability.append({'bin':deice_index,'bounds':[deice_index/5,(deice_index+1)/5],'n':len(points),
                            'predicted':deice_avg_pred,'observed':deice_rate,
                            'gap':abs(deice_avg_pred-deice_rate) if points else None})
    return deice_reliability
def deice_choose_operating_threshold(pairs,mapping,missed_cost=3.,false_cost=1.):
    if min(missed_cost,false_cost)<=0:
        raise ValueError('复核成本须为正')
    if not mapping.classification:
        return None
    labels = [(mapping.apply(deice_score),deice_point.target) for deice_score,deice_point in pairs if not deice_point.censored and deice_point.target is not None]
    if len({deice_label for _,deice_label in labels})<2:
        return None
    deice_cases = []
    for deice_level in (.15,.25,.35,.45,.55,.65,.75,.85):
        deice_missed = sum(deice_score<deice_level and deice_observed==1 for deice_score,deice_observed in labels)
        deice_unnecessary = sum(deice_score>=deice_level and deice_observed==0 for deice_score,deice_observed in labels)
        deice_cases.append({'threshold':deice_level,'missed':deice_missed,'unnecessary':deice_unnecessary,
                      'dispatch_loss':missed_cost*deice_missed+false_cost*deice_unnecessary})
    return {'minimum':min(deice_cases,key=lambda item:(item['dispatch_loss'],item['missed'],item['threshold'])),'grid':deice_cases}
