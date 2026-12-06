"""Decision-dependent Gaussian displacement measurements between two material exchanges."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from multiload_value import fit
from patch_recourse_policy import Case,costs
from patch_sensor_bank import CHANNELS
from patch_uncertainty import key_order
from strain_ablation import grouped_interval
from strain_exchange import ID


NOISE=(.025,.10,.25)
NOISY_METRICS=("violation_probability","mean_excess","mean_compliance","loss")


def likelihood(means, edges, sigma):
    prob=np.diff(ndtr((edges[None,:]-means[:,None])/sigma),axis=1)
    assert np.all(prob>=0)
    np.testing.assert_allclose(prob.sum(axis=1),1.,atol=1e-14)
    return prob


def information(prob):
    total=prob.mean(axis=0)
    valid=prob>0
    reference=np.broadcast_to(total,prob.shape)
    return float((prob[valid]*np.log2(prob[valid]/reference[valid])).sum()/prob.shape[0])


def terminal_choice(options,loss,law):
    return options[np.argmin(law.T@loss[options].T,axis=1)]


def outcome(fields,choice,law):
    return np.array([(v[choice].T*law).sum()/law.shape[0] for v in fields])


def constant(outcome_fields,i):
    return np.array([field[i].mean() for field in outcome_fields])


def optimum(values):
    return min(values,key=lambda p:p[0][-1])


class MeasurementCase:
    def __init__(self,bank,measurement,bins):
        self.case=Case(bank,exactly_two=True)
        self.bins=bins
        c=self.case
        s=measurement.set_index(["division","first","scenario"])
        self.firsts=[c.index[i][0] for i in c.before]
        self.fine_mesh=int(bank.division.iloc[0])
        self.id={k:bank[k].iloc[0] for k in ID}
        self.admissible=c.allowed
        self.candidates={}
        self.fields=(*key_order(c.g,c.r),costs(c.g,c.r))
        self.coarse_loss=costs(c.cg,c.cr)
        self.fine_loss=self.fields[-1]
        ids=[(first,code) for first in [0,*self.firsts] for code in c.scenarios]
        M=[]
        for d in (1,self.fine_mesh):
            table=s.loc[d]
            x=table[CHANNELS[0]].reindex(ids)
            assert x.notna().all() and table.index.is_unique
            arr=table[list(CHANNELS)].reindex(ids).to_numpy().reshape(-1,c.n,len(CHANNELS))
            assert np.isfinite(arr).all()
            M.append(arr)
        reference=np.max(np.abs(M[0][0]))
        assert reference>0
        self.scale=reference
        self.coarse,self.fine=[v/reference for v in M]
        self.x=c.states()
        self.static=int(self.admissible[np.argmin(self.fine_loss[self.admissible].mean(axis=1))])
        self.best_revealed=min(np.min(self.fine_loss[choices],axis=0).mean() for choices in c.blocks)

    def simulate(self,sigma):
        c=self.case
        channels=len(CHANNELS)
        rng=[]
        for t in range(channels):
            mu=self.coarse[:,:,t]
            limits=np.linspace(mu.min()-8*sigma,mu.max()+8*sigma,self.bins-1)
            edges=np.r_[-np.inf,limits,np.inf]
            rng.append(edges)
        self.candidates={}
        self.prior_coarse=[likelihood(self.coarse[0,:,t],rng[t],sigma) for t in range(channels)]
        prior_fine=[likelihood(self.fine[0,:,t],rng[t],sigma) for t in range(channels)]
        before,freeze_then_apply,combined,coarse_joint=[],[],[],[]
        physical=[]
        x,y1,y2=[],[],[]
        initial_losses=costs(c.g[c.before],c.r[c.before]).mean(axis=1)
        for i,(first,choices) in enumerate(zip(self.firsts,c.blocks)):
            for t,edges in enumerate(rng):
                cm,fm=self.coarse[i+1,:,t],self.fine[i+1,:,t]
                cp,fp=likelihood(cm,edges,sigma),likelihood(fm,edges,sigma)
                optimal=terminal_choice(choices,self.fine_loss,fp)
                oracle_score=outcome(self.fields,optimal,fp)
                rule=terminal_choice(choices,self.coarse_loss,cp)
                fine_given_coarse_score=outcome(self.fields,rule,fp)
                approximate_score=outcome((*key_order(c.cg,c.cr),self.coarse_loss),rule,cp)
                frozen_plan=terminal_choice(choices,self.fine_loss,prior_fine[t])
                frozen=outcome(self.fields,frozen_plan,prior_fine[t])
                if_used=outcome(self.fields,frozen_plan,fp)
                ic,ifine=information(cp),information(fp)
                self.candidates[i,t]=(fine_given_coarse_score,ifine)
                combined.append((oracle_score,first,t,ifine))
                coarse_joint.append((approximate_score,fine_given_coarse_score,first,t,ifine))
                before.append((frozen,first,t,information(prior_fine[t])))
                freeze_then_apply.append((frozen,if_used,first,t,ifine))
                spread=np.abs(cm[:,None]-cm[None,:])[np.triu_indices(c.n,1)]
                onehot=np.eye(channels)[t]
                x.append(np.r_[self.x[i],cm,self.coarse[0,:,t],spread,
                              ic,information(self.prior_coarse[t]),cp.max(axis=0).sum()/c.n,
                              sigma,onehot])
                y1.append(initial_losses[i])
                y2.append(fine_given_coarse_score[-1])
                physical.append(dict(**self.id,mesh=self.fine_mesh,noise=sigma,first=first,test=CHANNELS[t],
                                     information_coarse_bits=ic,information_fine_bits=ifine,
                                     information_initial_fine_bits=information(prior_fine[t]),
                                     loss_coarse=approximate_score[-1],loss_fine=fine_given_coarse_score[-1],
                                     loss_oracle=oracle_score[-1]))
        best_joint=optimum(combined)
        fixed=constant(self.fields,self.static)
        # A fully informed second exchange and an ignored reading bound this finite decision.
        assert self.best_revealed-1e-12<=best_joint[0][-1]<=fixed[-1]+1e-12
        early=[]
        for t,p in enumerate(prior_fine):
            plan=terminal_choice(self.admissible,self.fine_loss,p)
            early.append((outcome(self.fields,plan,p),-1,t,information(p)))
        m=int(np.argmax([information(p) for p in prior_fine]))
        fixed_test=optimum([x for x in combined if x[2]==m])
        chosen_coarse=min(coarse_joint,key=lambda v:v[0][-1])[1:]
        frozen_applied=min(freeze_then_apply,key=lambda v:v[0][-1])[1:]
        before_choice=optimum(before)
        assert optimum(early)[0][-1]<=before_choice[0][-1]+1e-12
        first_additive=c.additive_first()
        greedy=np.argmin(self.coarse_loss[c.before].mean(axis=1))
        score={
            "precommitted_oracle":(fixed,int(c.index[self.static][0]),-1,0.),
            "measure_before_first_oracle":optimum(early),
            "measure_after_first_oracle":best_joint,
            "fixed_test_oracle":fixed_test,
            "unchanged_signal_oracle":before_choice,
            "unchanged_signal_rule_on_actual_reads":frozen_applied,
            "coarse_joint_search":chosen_coarse,
            "coarse_additive":self.heuristic(first_additive,physical),
            "coarse_immediate":self.heuristic(greedy,physical),
        }
        return score,physical,np.asarray(x),np.asarray(y1),np.asarray(y2)

    def heuristic(self,i,physical):
        good=physical[i*len(CHANNELS):(i+1)*len(CHANNELS)]
        t=int(np.argmax([c["information_coarse_bits"] for c in good]))
        val,info=self.candidates[i,t]
        return val,self.firsts[i],t,info


def bundle(root,kind,mesh,bins):
    raw=pd.read_csv(root/f"patch_uncertainty_{kind}_{mesh}x_pads.csv")
    disp=pd.read_csv(root/f"patch_sensor_{kind}_{mesh}x.csv")
    lookup=dict(list(disp.groupby(ID,sort=False)))
    return [MeasurementCase(g,lookup[key],bins) for key,g in raw.groupby(ID,sort=False)]


def fit_models(root,bins):
    train=bundle(root,"train",2,bins)
    matrices,left,right=[],[],[]
    for case in train:
        for sigma in NOISE:
            _,_,a,y1,y2=case.simulate(sigma)
            matrices.append(a)
            left.append(y1)
            right.append(y2)
    x=np.vstack(matrices)
    print("physical first/test/noise labels",len(x),"training starts",len(train))
    return fit(x,np.concatenate(left)),fit(x,np.concatenate(right))


def evaluation(root,mesh,bins,estimators):
    results,options=[],[]
    for case in bundle(root,"external",mesh,bins):
        for sigma in NOISE:
            score,info,x,_,_=case.simulate(sigma)
            options.extend(info)
            if estimators is not None:
                j1=int(estimators[0].predict(x).reshape(-1,4).mean(axis=1).argmin())
                j2,t2=divmod(int(estimators[1].predict(x).argmin()),len(CHANNELS))
                score["fitted_immediate"]=case.heuristic(j1,info)
                val,effect=case.candidates[j2,t2]
                score["fitted_two_stage"]=(val,case.firsts[j2],t2,effect)
            for name,(m,i,t,entropy) in score.items():
                results.append(dict(**case.id,mesh=mesh,bins=bins,noise=sigma,method=name,first=i,
                                    test=CHANNELS[t] if t>=0 else "none",info_bits=entropy,
                                    **dict(zip(NOISY_METRICS,m))))
    return pd.DataFrame(results),pd.DataFrame(options)


def summary(d):
    mid=d[np.isclose(d.noise,.10)]
    print(mid.groupby("method")[[*NOISY_METRICS,"info_bits"]].mean().round(6).to_string())
    table=mid.pivot(index=ID,columns="method",values=list(NOISY_METRICS))
    for baseline,m in (
        ("precommitted_oracle","measure_after_first_oracle"),
        ("unchanged_signal_oracle","measure_after_first_oracle"),
        ("measure_before_first_oracle","measure_after_first_oracle"),
        ("fixed_test_oracle","measure_after_first_oracle"),
        ("coarse_additive","fitted_two_stage"),
        ("fitted_immediate","fitted_two_stage"),
    ):
        if m not in mid.method.values:
            continue
        loss=table.loss[baseline]-table.loss[m]
        f=100*(table.violation_probability[baseline]-table.violation_probability[m])
        g=100*(table.mean_compliance[baseline]-table.mean_compliance[m])
        print(baseline,"->",m,"loss difference",loss.mean(),grouped_interval(loss),
              "failure improvement pp",f.mean(),grouped_interval(f),
              "compliance pp",g.mean(),grouped_interval(g))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--bins",type=int,default=192)
    ap.add_argument("--no-learn",action="store_true")
    args=ap.parse_args()
    root=Path("results")
    estimators=None if args.no_learn else fit_models(root,args.bins)
    tag="" if estimators is not None else "_oracle"
    for mesh in (2,4):
        result,options=evaluation(root,mesh,args.bins,estimators)
        result.to_csv(root/f"patch_sensor_plans_{mesh}x_{args.bins}{tag}.csv",index=False)
        options.to_csv(root/f"patch_sensor_options_{mesh}x_{args.bins}{tag}.csv",index=False)
        print("mesh",mesh,"bins",args.bins)
        summary(result)


if __name__=="__main__":
    main()

