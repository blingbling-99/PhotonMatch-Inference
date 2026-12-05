"""Fixed-support covariance-aware relative-pose refinement."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REFINE_CONFIG = dict(method='trf', loss='soft_l1', f_scale=2.0, max_nfev=50, ftol=1e-6, xtol=1e-6, gtol=1e-6)


def skew(t):
    x, y, z = t
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def tangent_basis(t):
    t = np.asarray(t, np.float64)
    t = t / np.linalg.norm(t)
    axis = np.eye(3)[np.argmin(np.abs(t))]
    b0 = np.cross(t, axis)
    b0 /= np.linalg.norm(b0)
    return np.column_stack([b0, np.cross(t, b0)])


def pose_from_parameters(p, R0, t0, basis):
    R = Rotation.from_rotvec(p[:3]).as_matrix() @ R0
    u = basis @ p[3:]
    theta = np.linalg.norm(p[3:])
    t = np.cos(theta) * t0 + np.sinc(theta / np.pi) * u
    return R, t / np.linalg.norm(t)


def signed_residual(R, t, x_A, x_B, Sigma_A, Sigma_B):
    """Signed double-ended covariance-normalized epipolar residual."""
    E = skew(t) @ R
    Ea = x_A @ E.T
    Etb = x_B @ E
    e = np.einsum('ni,ni->n', x_B, Ea)
    j_A, j_B = Etb[:, :2], Ea[:, :2]
    v = np.einsum('ni,nij,nj->n', j_A, Sigma_A, j_A) + np.einsum('ni,nij,nj->n', j_B, Sigma_B, j_B)
    return e / np.sqrt(np.maximum(v, 1e-12))


def robust_objective(r):
    # scipy cost: .5 * f_scale**2 * sum(rho((r/f_scale)**2)).
    return float(4. * np.sum(np.sqrt(1. + np.square(r / 2.)) - 1.))


def cheirality_count(R, t, x_A, x_B):
    """Same positive-depth and distanceThresh=50 convention as parent recoverPose."""
    P_A = np.column_stack([np.eye(3), np.zeros(3)])
    P_B = np.column_stack([R, t])
    Q = cv2.triangulatePoints(P_A, P_B, np.ascontiguousarray(x_A[:, :2].T), np.ascontiguousarray(x_B[:, :2].T))
    positive = Q[2] * Q[3] > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = Q / Q[3]
    positive &= np.isfinite(Q).all(0) & (Q[2] < 50.)
    QB = P_B @ Q
    positive &= (QB[2] > 0.) & (QB[2] < 50.)
    return int(positive.sum())


def refine(R0, t0, x_A, x_B, Sigma_A, Sigma_B, mask):
    """Return a legal 5-DOF pose or the unchanged B initialization.

    mask is the parent's original RANSAC mask in canonical candidate-ID order.
    No support is recomputed, filtered, or changed by any arm.
    """
    R0 = np.asarray(R0, np.float64)
    t0 = np.asarray(t0, np.float64).reshape(3)
    original_t0 = t0.copy()
    t0 = t0 / np.linalg.norm(t0)
    mask = np.asarray(mask, bool).reshape(-1)
    info = dict(fallback=0, fallback_reason='', support=int(mask.sum()), nfev=0, njev=0, optimizer_status=0)

    def fallback(reason):
        info.update(fallback=1, fallback_reason=reason)
        return R0.copy(), original_t0.copy(), info

    if mask.sum() < 8:
        return fallback('INSUFFICIENT_FIXED_SUPPORT')
    a, b = np.asarray(x_A, np.float64)[mask], np.asarray(x_B, np.float64)[mask]
    sa, sb = np.asarray(Sigma_A, np.float64)[mask], np.asarray(Sigma_B, np.float64)[mask]
    if a.shape[1:] == (2,):
        a, b = np.column_stack([a, np.ones(len(a))]), np.column_stack([b, np.ones(len(b))])
    if not all(np.isfinite(v).all() for v in (a, b, sa, sb)):
        return fallback('NONFINITE_FIXED_INPUT')
    if not all(np.allclose(v, v.swapaxes(-1, -2), atol=1e-12, rtol=1e-10) and np.all(np.linalg.eigvalsh(v) > 0) for v in (sa, sb)):
        return fallback('INVALID_FIXED_COVARIANCE')
    basis = tangent_basis(t0)

    def residual(p):
        R, t = pose_from_parameters(p, R0, t0, basis)
        return signed_residual(R, t, a, b, sa, sb)

    try:
        r0 = residual(np.zeros(5))
        if not np.isfinite(r0).all():
            return fallback('NONFINITE_INITIAL_RESIDUAL')
        initial_cost = robust_objective(r0)
        info.update(initial_objective=initial_cost)
        opt = least_squares(residual, np.zeros(5), **REFINE_CONFIG)
        info.update(nfev=int(opt.nfev), njev=int(opt.njev or 0), optimizer_status=int(opt.status), optimizer_success=bool(opt.success), final_objective=float(opt.cost))
        if not np.isfinite(opt.x).all() or not np.isfinite(opt.fun).all() or not np.isfinite(opt.cost):
            return fallback('NONFINITE_OUTPUT')
        if not opt.cost < initial_cost - 1e-12 * max(1., initial_cost):
            return fallback('FIXED_OBJECTIVE_NOT_DECREASED')
        R, t = pose_from_parameters(opt.x, R0, t0, basis)
        if not np.isfinite(R).all() or not np.isfinite(t).all() or abs(np.linalg.det(R) - 1.) > 1e-8 or not np.allclose(R.T @ R, np.eye(3), atol=1e-8, rtol=0):
            return fallback('INVALID_POSE')
        plus, minus = cheirality_count(R, t, a, b), cheirality_count(R, -t, a, b)
        # Sign is determined on this same fixed support, never from GT. A tie
        # follows the parent direction to make the ambiguity deterministic.
        if minus > plus or (minus == plus and np.dot(t, t0) < 0):
            t = -t
        info.update(positive_support=max(plus, minus), sign_counts=[plus, minus])
        if max(plus, minus) < 8:
            return fallback('INSUFFICIENT_REFINED_CHEIRALITY')
        return R, t, info
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, cv2.error) as exc:
        info['exception'] = type(exc).__name__ + ': ' + str(exc)
        return fallback('NUMERICAL_FAILURE')
