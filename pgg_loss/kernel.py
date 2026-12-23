"""逐事件异步Fermi更新；不同参数/种子可以并行，同一格点内严格顺序更新。"""
import math
try:
    from numba import njit
    NUMBA=True
except ImportError:
    NUMBA=False

def probability(pi_i,pi_j,K):
    if not math.isfinite(K) or K<=0: raise ValueError('K必须为有限正数')
    z=(pi_j-pi_i)/K
    if z>=0:return 1./(1.+math.exp(-z))
    e=math.exp(z);return e/(1.+e)

def advance_python(grid,groups,codes,population,pay_lut,loss_lut,weights,
                   K,rng,start,updates,first_absence,loss_sum,cum_loss,cum_welfare,ideal):
    V=len(grid);G=groups.shape[1]
    for step in range(updates):
        absolute=start+step
        # 累计值是每MCS起点账面状态之和，不是收益函数被调用的次数。
        if absolute%V==0:
            ell=loss_sum/(G*V)
            cum_loss+=ell
            cum_welfare+=ideal*((population[0]+population[3])/V)-ell
        i=rng.integers(0,V); direction=rng.integers(1,G); u=rng.random()
        j=groups[i,direction]; old=int(grid[i]);new=int(grid[j])
        if old==new:continue
        pi_i=0.;pi_j=0.
        for k in range(G):
            pi_i+=pay_lut[codes[groups[i,k]],old]
            pi_j+=pay_lut[codes[groups[j,k]],new]
        z=(pi_j-pi_i)/K
        if z>=0.:prob=1./(1.+math.exp(-z))
        else:
            e=math.exp(z);prob=e/(1.+e)
        if u<prob:
            grid[i]=new;population[old]-=1;population[new]+=1
            if population[old]==0 and first_absence[old]<0:first_absence[old]=absolute+1
            delta=weights[new]-weights[old]
            for k in range(G):
                center=groups[i,k];previous=codes[center];now=previous+delta
                loss_sum+=loss_lut[now]-loss_lut[previous]
                codes[center]=now
    return loss_sum,cum_loss,cum_welfare

advance_numba=njit(cache=True)(advance_python) if NUMBA else None
