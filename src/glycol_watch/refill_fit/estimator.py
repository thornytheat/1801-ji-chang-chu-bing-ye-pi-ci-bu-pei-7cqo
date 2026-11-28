import numpy as np


def deice_augment(matrix):
    deice_strength, deice_ice, deice_time, deice_volume = matrix[:,:4].T
    return np.column_stack((np.ones(len(matrix)), matrix, np.maximum(deice_ice-.60,0.)*deice_volume, (1.-deice_time)*deice_strength))


def train(x, y, censored):
    deice_design = deice_augment(x)
    deice_penalty = np.diag([0]+[.65]*x.shape[1]+[2.4,1.2])
    censored = np.asarray(censored,dtype=bool)
    if censored.shape != y.shape:
        raise ValueError('删失标记与标签数量不一致')
    # 足量确认单按普通平方误差；限量供给单只提供需求下界，预估低于已交付量时按短缺平方惩罚
    deice_exact = ~censored
    deice_base_design, deice_base_target = deice_design[deice_exact], y[deice_exact]
    deice_bound_design, deice_bound_target = deice_design[censored], y[censored]

    def deice_objective(parameters):
        deice_residual = deice_base_target-deice_base_design@parameters
        deice_short = np.maximum(deice_bound_target-deice_bound_design@parameters,0.)
        return float(deice_residual@deice_residual+deice_short@deice_short+parameters@(deice_penalty@parameters))

    deice_active = np.zeros(len(deice_bound_target),dtype=bool)
    deice_best = None
    for _ in range(40):
        deice_design_active = np.vstack((deice_base_design,deice_bound_design[deice_active]))
        deice_target_active = np.concatenate((deice_base_target,deice_bound_target[deice_active]))
        deice_parameters = np.linalg.solve(deice_design_active.T@deice_design_active+deice_penalty,
                                           deice_design_active.T@deice_target_active)
        deice_score = deice_objective(deice_parameters)
        if deice_best is None or deice_score < deice_best[0]-1e-12:
            deice_best = deice_score, deice_parameters
        deice_violated = deice_bound_target-deice_bound_design@deice_parameters > 1e-9
        if np.array_equal(deice_violated,deice_active):
            break
        deice_active = deice_violated
    deice_parameters = deice_best[1]
    deice_residual = deice_base_target-deice_base_design@deice_parameters
    deice_shortfall = np.maximum(deice_bound_target-deice_bound_design@deice_parameters,0.)
    return lambda matrix: deice_augment(matrix)@deice_parameters, {
        'intercept': float(deice_parameters[0]), 'coefficients': deice_parameters[1:].tolist(),
        'fit_mae': float(np.mean(np.abs(deice_residual))) if len(deice_residual) else None,
        'censored_bounds': int(len(deice_bound_target)),
        'bound_shortfall': float(np.mean(deice_shortfall)) if len(deice_shortfall) else 0.,
        'ridge': .65,
    }
