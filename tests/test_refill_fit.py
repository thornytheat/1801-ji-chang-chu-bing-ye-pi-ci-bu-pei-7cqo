from dataclasses import replace
import numpy as np
import pytest
from glycol_watch.refill_fit.service import deice_fit,deice_paired,deice_local_sensitivity
from glycol_watch.refill_fit.diagnosis import deice_stable_slice,deice_error_band
from glycol_watch.frost_curve.service import deice_signal_row

def test_batch_and_singleton_agree(session):
    # TRAP-53
    deice_result=deice_stable_slice(session.model,list(session.live_signals.values())[::2])
    assert deice_result['passed'] and deice_result['samples']>=10


def test_shape_validation_rejects_ragged_projection(session):
    with pytest.raises(ValueError,match='列数'):
        session.model.batch(np.ones((7,4)))
    with pytest.raises(ValueError,match='非有限'):
        session.model.batch(np.full((7,8), np.inf))
    assert session.model.batch(np.empty((0,8))).shape==(0,)


def test_model_parameter_signature_has_no_holdout(session):
    deice_matured=tuple(deice_signal_row(row) for row in session.replay.fit.booked)
    assert deice_fit(deice_matured).describe()==session.model.describe()
    deice_modified=replace(deice_matured[0],target=1.-deice_matured[0].target if session.model.classification else deice_matured[0].target+4)
    assert deice_fit((deice_modified,)+deice_matured[1:]).parameters['fit_sha256']!=session.model.parameters['fit_sha256']


def test_duplicate_fit_cannot_silently_change_weight(session):
    row=deice_signal_row(session.replay.fit.booked[0])
    with pytest.raises(ValueError,match='重复'):
        deice_fit([row]*13)


def test_sensitivity_matches_independent_probe(session):
    ticket=next(iter(session.live_signals.values()))
    deice_base=session.model.predict(ticket.number)
    deice_facts=deice_local_sensitivity(session.model,ticket)
    deice_revised=list(ticket.number)
    deice_revised[0]+=.04
    assert deice_facts[0]['difference']==pytest.approx(session.model.predict(deice_revised)-deice_base,abs=1e-8)
    assert len(deice_facts)==8


def test_training_error_summary_matches_paired_projection(session):
    rows=tuple(deice_signal_row(row) for row in session.replay.fit.booked)
    deice_actual=deice_error_band(session.model,rows)
    deice_comparison=[abs(deice_estimate-row.target) for deice_estimate,row in deice_paired(session.model,rows) if not row.censored]
    assert deice_actual['count']==len(deice_comparison)
    assert deice_actual['maximum']==max(deice_comparison)


def test_grouped_effects_match_raw_training(session):
    from glycol_watch.refill_fit.service import deice_grouped_fit_effects
    deice_groups=deice_grouped_fit_effects(session.model,session.training)
    expected=sum(not deice_record.censored for deice_record in session.training)
    assert sum(deice_group['votes'] for deice_group in deice_groups)==expected
    for deice_group in deice_groups:
        assert deice_group['prediction_min']<=deice_group['prediction_max']
        assert deice_group['underestimate_count']+deice_group['overestimate_count']<=deice_group['votes']


def test_physical_bounds_equal_direct_scoring(session):
    from glycol_watch.refill_fit.service import deice_measurement_uncertainty
    from glycol_watch.frost_curve.service import deice_perturbation_paths
    deice_paths=deice_perturbation_paths(session.replay.live[0],session.geometry)
    deice_reported=deice_measurement_uncertainty(session.model,deice_paths)
    for item,expected in zip(deice_reported,deice_paths,strict=True):
        deice_estimate=session.model.predict(expected['upper_input'])
        assert item['forecast_at_high']==pytest.approx(deice_estimate,abs=1e-8)
        assert item['forecast_at_high']-item['forecast_at_low']==item['marginal_difference']
    assert not deice_measurement_uncertainty(session.model,[])


def test_attribution_shares_reconcile(session):
    from glycol_watch.refill_fit.service import deice_attribution_breakdown
    row=next(iter(session.live_signals.values()))
    deice_facts=deice_attribution_breakdown(session.model,row)
    deice_magnitudes=[abs(item['difference']) for item in deice_facts]
    assert deice_magnitudes==sorted(deice_magnitudes,reverse=True)
    expected=1 if any(deice_magnitudes) else 0
    assert sum(row['share'] for row in deice_facts)==pytest.approx(expected)


def test_supply_limited_rows_raise_fit_toward_bounds(session):
    # 限量供给单不丢弃:已交付量作为需求下界把过低的预估拉起
    deice_exact=[row for row in session.training if not row.censored][:20]
    deice_base=deice_fit(deice_exact)
    deice_probe=deice_exact[0].number
    deice_limited=replace(deice_exact[0],reference='BOUND-HIGH',target=deice_base.predict(deice_probe)+30.,censored=True)
    deice_raised=deice_fit(deice_exact+[deice_limited])
    assert deice_raised.training_count==21
    assert deice_raised.parameters['censored_bounds']==1
    assert deice_raised.parameters['bound_shortfall']>0
    assert deice_raised.predict(deice_probe)>deice_base.predict(deice_probe)


def test_supply_limited_bounds_below_forecast_leave_weights_untouched(session):
    # 预估已高于已交付量时下界不约束;但若误当足量标签会把预估拉低
    deice_exact=[row for row in session.training if not row.censored][:20]
    deice_base=deice_fit(deice_exact)
    deice_probe=deice_exact[0].number
    deice_low=replace(deice_exact[0],reference='BOUND-LOW',target=max(0.,deice_base.predict(deice_probe)-30.),censored=True)
    deice_still=deice_fit(deice_exact+[deice_low])
    assert deice_still.parameters['intercept']==deice_base.parameters['intercept']
    assert deice_still.parameters['coefficients']==deice_base.parameters['coefficients']
    assert deice_still.parameters['bound_shortfall']==0.
    deice_as_exact=deice_fit(deice_exact+[replace(deice_low,reference='BOUND-AS-EXACT',censored=False)])
    assert deice_as_exact.parameters['coefficients']!=deice_base.parameters['coefficients']
    assert deice_as_exact.predict(deice_probe)<deice_base.predict(deice_probe)


def test_fit_requires_full_supply_support(session):
    deice_exact=[row for row in session.training if not row.censored]
    deice_limited=[replace(row,reference=f'LIM-{index}',censored=True) for index,row in enumerate(deice_exact[:5])]
    with pytest.raises(ValueError,match='足量'):
        deice_fit(deice_exact[:11]+deice_limited)
    deice_model=deice_fit(deice_exact[:12]+deice_limited)
    assert deice_model.training_count==17
    assert deice_model.parameters['censored_bounds']==5


def test_restored_model_replays_signed_weights(session):
    from glycol_watch.refill_fit.service import deice_restore_model
    from glycol_watch.frost_curve.service import deice_as_matrix
    deice_revived=deice_restore_model(session.model.describe())
    assert deice_revived is not None and deice_revived.describe()==session.model.describe()
    deice_rows=list(session.live_signals.values())[::3]
    assert deice_revived.batch(deice_as_matrix(deice_rows)).tolist()==session.model.batch(deice_as_matrix(deice_rows)).tolist()
    assert deice_restore_model(None) is None
    assert deice_restore_model({'estimator':'other'}) is None
    assert deice_restore_model({'estimator':session.model.name,'features':8,
                                'parameters':{'fallback':'SINGLE_CLASS_TRAINING','prior':.5}}) is None
    deice_broken=session.model.describe()
    deice_broken['parameters']={**deice_broken['parameters'],'coefficients':deice_broken['parameters']['coefficients'][:-1]}
    assert deice_restore_model(deice_broken) is None
