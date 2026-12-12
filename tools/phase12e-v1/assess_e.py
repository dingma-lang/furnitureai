"""One grouped CPU assessment on the original 12D training partition."""
import os
import numpy as np
import torch
from dataset_e import OUT,load,budget,sha,read,write
from verify_e import seals
from spatial_e import PLAN,HERE,check
from regression_e import cross_validate


def validate():
    data=read(OUT/'preflight.json')
    check(data['verified']['neutral_and_disabled'] and
          all(data['verified'][k]==v for k,v in seals().items()),'Historical drift')
    check(not torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    budget()
    return data


def main():
    data=validate()
    X,y,keys=load()
    pins={k:sha(HERE/k) for k in ('regression_e.py','assess_e.py','plan.json','spatial_e.py')}
    check(np.isfinite(X).all() and len(set(keys[:,0]))==16 and len(set(keys[:,2]))==22,'Training inputs')
    write(OUT/'cv-intent.json',dict(preflight=sha(OUT/'preflight.json'),pins=pins))
    result,predictions=cross_validate(X,y,keys)
    write(OUT/'oof.json',dict(keys=keys.tolist(),y=y.tolist(),**{k:p.tolist() for k,p in predictions.items()}))
    write(HERE/'assessment.json',dict(**result,preflight=data,intent=sha(OUT/'cv-intent.json'),
          oof=sha(OUT/'oof.json'),pins=pins,numpy=np.__version__))
    print(result['gate'],result['paired'],budget())
    for k,m in result['measures'].items():
        print(k,m)


if __name__=='__main__':
    main()
