"""Check equality of full-pretrain and reference-only starting states."""
from types import SimpleNamespace
import json
import torch

from experiment.weak_formal.fast_train import ROOT, PANELS, paths, read_csv, write_csv, digest
from experiment.weak_formal.discovery import OUT
from msl.split_learning.aggregation import initialize_reference_encoders
from msl.split_learning.common import _load_assignments
from msl.split_learning.scheduling import canonicalize_groups


class State:
    def __init__(self,values):
        self.values=values

    def state_dict(self):
        return self.values


def main():
    rows=[]
    for ds,n in PANELS.items():
        for f in range(n):
            src=paths(ds,f)[1]/ds
            data=read_csv(ROOT/ds/str(f)/'discovery.csv')
            g=canonicalize_groups(_load_assignments(src/'discovery/assignments.csv','isodata'))
            assert len(data)==3 and all(json.loads(r['groups'])==g for r in data)
            clients={}
            ckpts={cid:src/'encoders'/f'{cid}.pt' for cid in sorted(g)}
            for cid,path in ckpts.items():
                values=torch.load(path,map_location='cpu',weights_only=False)['state_dict']
                clients[cid]=SimpleNamespace(encoder=State(values),optimizer=None)
            log=initialize_reference_encoders(clients,g)
            for k,r in log['clusters'].items():
                ref=r['reference_client_id']
                assert ref==min(r['members']) and not r['incompatible_clients']
                state=torch.load(ckpts[ref],map_location='cpu',weights_only=False)['state_dict']
                for cid in r['members']:
                    actual=clients[cid].encoder.state_dict()
                    assert set(actual)==set(state) and all(torch.equal(actual[t],v) for t,v in state.items())
                rows.append(dict(dataset=ds,fold=f,group=k,ref=ref,identical=len(r['members']),
                                 path=str(ckpts[ref]),sha256=digest(ckpts[ref])))
    assert len(rows)==25 and sum(r['identical'] for r in rows)==250
    write_csv(OUT/'fast_reference_check.csv',rows)


if __name__=='__main__':
    main()
