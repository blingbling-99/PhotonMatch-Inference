"""Calibrated CPU relative-pose initialization with OpenCV."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import cv2

@dataclass(frozen=True)
class Config:
    threshold_normalized: float = 0.001
    prob: float = 0.999
    maxIters: int = 10000
    min_input_correspondences: int = 8
    distanceThresh: float = 50.0
    seeds: tuple = (0,1,2)
    threads: int = 1
    undistort_max_iterations: int = 30
    undistort_epsilon: float = 1e-12

def array_hash(**arrays):
    h=hashlib.sha256()
    for name,v in sorted(arrays.items()):
        a=np.ascontiguousarray(v);h.update(json.dumps([name,a.dtype.str,list(a.shape)]).encode());h.update(a.tobytes())
    return h.hexdigest()

def camera_validated(camera):
    if camera.get('pixel_convention')!='integer_centres':raise ValueError('PIXEL_CONVENTION_UNSUPPORTED')
    if not isinstance(camera.get('domain_id'),str) or not camera['domain_id']:raise ValueError('DOMAIN_ID_REQUIRED')
    K=np.asarray(camera['K'],dtype=np.float64)
    if K.shape!=(3,3) or not np.isfinite(K).all():raise ValueError('K_SHAPE_OR_NONFINITE')
    if K[0,0]<=0 or K[1,1]<=0:raise ValueError('K_FOCAL_NONPOSITIVE')
    if abs(np.linalg.det(K))<1e-15:raise ValueError('K_SINGULAR')
    if not np.allclose(K[2],[0,0,1],rtol=0,atol=1e-14) or K[0,1]!=0 or K[1,0]!=0:raise ValueError('K_CONVENTION_UNSUPPORTED')
    if any(not isinstance(camera.get(k),(int,np.integer)) or camera[k]<=0 for k in ['width','height']):raise ValueError('IMAGE_DIMENSIONS_INVALID')
    d=np.asarray(camera.get('distortion',[]),dtype=np.float64)
    if not np.isfinite(d).all():raise ValueError('DISTORTION_NONFINITE')
    if camera.get('model')=='PINHOLE_UNDISTORTED':
        if camera.get('image_domain')!='UNDISTORTED_PIXELS' or d.size!=0:raise ValueError('UNDISTORTED_DECLARATION_INVALID')
    elif camera.get('model')=='OPENCV_BROWN5':
        if camera.get('image_domain')!='RAW_DISTORTED_PIXELS' or d.shape!=(5,):raise ValueError('DISTORTED_DECLARATION_INVALID')
    else:raise ValueError('CAMERA_MODEL_UNSUPPORTED')
    return K,d

class RelativePoseSolver:
    def __init__(self,ledger,config=Config(),backend=cv2,backend_kind='opencv_cpu'):
        if config!=Config():raise ValueError('UNREGISTERED_CONFIG: this frozen version accepts only Config()')
        self.ledger,self.cfg,self.backend,self.backend_kind=ledger,config,backend,backend_kind
    def _normal(self,p,K,d,model):
        if model=='PINHOLE_UNDISTORTED':
            h=np.column_stack([p,np.ones(len(p))])@np.linalg.inv(K).T
            return np.ascontiguousarray(h[:,:2]/h[:,2:],dtype=np.float64)
        self.ledger.record('undistortPointsIter','opencv_cpu',K=K.tolist(),distortion=d.tolist(),criteria=[3,self.cfg.undistort_max_iterations,self.cfg.undistort_epsilon])
        return cv2.undistortPointsIter(p.reshape(-1,1,2),K,d,None,None,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,self.cfg.undistort_max_iterations,self.cfg.undistort_epsilon)).reshape(-1,2)
    def solve(self,ids,pixels_i,pixels_j,camera_i,camera_j,seed):
        self.ledger.record('pipeline',self.backend_kind,seed=int(seed))
        result={'status':'INVALID_INPUT','reason':None,'R':None,'t':None,'candidate_support':[],'seed':int(seed),'selected_candidate':None}
        try:
            ids=np.asarray(ids);p=np.asarray(pixels_i,dtype=np.float64);q=np.asarray(pixels_j,dtype=np.float64)
            if ids.ndim!=1 or ids.dtype.kind not in 'iu':raise ValueError('IDS_REQUIRE_INTEGER_VECTOR')
            if p.shape!=(len(ids),2) or q.shape!=p.shape:raise ValueError('CORRESPONDENCE_LENGTH_OR_SHAPE')
            if len(np.unique(ids))!=len(ids):raise ValueError('DUPLICATE_IDS')
            if not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('NONFINITE_PIXELS')
            if seed not in self.cfg.seeds:raise ValueError('SEED_NOT_REGISTERED')
            K0,d0=camera_validated(camera_i);K1,d1=camera_validated(camera_j)
            if len(ids)<self.cfg.min_input_correspondences:raise ValueError('INSUFFICIENT_INPUT_LT8')
            order=np.argsort(ids,kind='stable');ids=ids[order].astype('<i8');p=p[order];q=q[order]
            result['canonical_pixel_hash']=array_hash(ids=ids,pixels_i=p,pixels_j=q,unit_weights=np.ones(len(ids)))
            a=self._normal(p,K0,d0,camera_i['model']);b=self._normal(q,K1,d1,camera_j['model'])
            if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('NORMALIZATION_NONFINITE')
            result['normalized_consumer_hash']=array_hash(ids=ids,points_i=a,points_j=b)
            result['ids']=ids.tolist();result['normalized_points_i']=a.tolist();result['normalized_points_j']=b.tolist()
        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
            result['reason']=str(exc);return result
        cv2.setNumThreads(1);cv2.setRNGSeed(int(seed))
        self.ledger.record('findEssentialMat',self.backend_kind,method='RANSAC',cameraMatrix=np.eye(3).tolist(),threshold=self.cfg.threshold_normalized,prob=self.cfg.prob,maxIters=self.cfg.maxIters,seed=int(seed),input_hash=result['normalized_consumer_hash'])
        try:
            E,mask=self.backend.findEssentialMat(a,b,cameraMatrix=np.eye(3),method=cv2.RANSAC,prob=self.cfg.prob,threshold=self.cfg.threshold_normalized,maxIters=self.cfg.maxIters)
        except cv2.error as exc:
            result.update(status='BACKEND_ERROR',reason=str(exc));return result
        if E is None:
            result.update(status='NO_ESSENTIAL_MATRIX',reason='backend returned None');return result
        E=np.asarray(E)
        if E.ndim!=2 or E.shape[1]!=3 or E.shape[0]%3 or E.shape[0]<3 or not np.isfinite(E).all():
            result.update(status='INVALID_ESSENTIAL_MATRIX',reason='expected finite vertical 3x3 blocks');return result
        if mask is None or np.asarray(mask).size!=len(ids):
            result.update(status='INVALID_RANSAC_MASK',reason='missing or wrong length');return result
        original_mask=np.asarray(mask,dtype=np.uint8).reshape(-1,1).copy()
        result['E']=E.tolist();result['ransac_mask']=original_mask.ravel().tolist();best=None
        for k in range(E.shape[0]//3):
            independent_mask=original_mask.copy()
            self.ledger.record('recoverPose',self.backend_kind,candidate_index=k,distanceThresh=self.cfg.distanceThresh,cameraMatrix=np.eye(3).tolist(),mask_input_hash=array_hash(mask=independent_mask),input_hash=result['normalized_consumer_hash'])
            try:
                out=self.backend.recoverPose(E[3*k:3*k+3].copy(),a,b,cameraMatrix=np.eye(3),distanceThresh=self.cfg.distanceThresh,mask=independent_mask)
            except cv2.error as exc:
                result.update(status='BACKEND_ERROR',reason=str(exc));return result
            if len(out)!=5:
                result.update(status='API_OVERLOAD_MISMATCH',reason=f'recoverPose returned {len(out)}, expected 5');return result
            count,R,t,positive_mask,triangulated=out
            R=np.asarray(R);t=np.asarray(t).reshape(-1)
            if R.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(t).all() or np.linalg.norm(t)<=1e-12 or not np.allclose(R.T@R,np.eye(3),atol=1e-6,rtol=0) or abs(np.linalg.det(R)-1)>1e-6:
                result.update(status='INVALID_RECOVERED_POSE',reason=f'candidate {k} nonfinite/invalid R or t');return result
            result['candidate_support'].append(int(count))
            if best is None or count>best[0]:best=(int(count),R,t,k,np.asarray(positive_mask))
        if best[0]<self.cfg.min_input_correspondences:
            result.update(status='INSUFFICIENT_CHEIRALITY',reason=f'positive-depth support {best[0]} < 8');return result
        result.update(status='SUCCESS',reason=None,R=best[1].tolist(),t=best[2].tolist(),selected_candidate=best[3],cheirality_support=best[0],positive_mask=best[4].ravel().tolist())
        return result
