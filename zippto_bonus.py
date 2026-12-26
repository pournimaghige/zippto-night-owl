import pandas as pd
o=pd.read_csv('orders.csv'); raw=len(o)
utc=o.created_at.str.endswith('Z').sum()
t=pd.to_datetime(o.created_at.str.rstrip('Z').str.replace('T',' '))
t[o.created_at.str.endswith('Z')]+=pd.Timedelta('5h30m'); o['ist']=t
o['city']=o.city.str.strip().str.lower().map({'bengaluru':'Bengaluru','bangalore':'Bengaluru','blr':'Bengaluru','mumbai':'Mumbai','bombay':'Mumbai','gurugram':'Gurugram','gurgaon':'Gurugram','hyderabad':'Hyderabad','hyd':'Hyderabad'})
cols=['customer_id','store_id','city','ist','status','gmv','discount']
print('conflicting copies',(o.groupby('order_id')[cols].nunique()>1).sum().to_dict())
u=o.drop_duplicates('order_id'); print('raw',raw,'dups',raw-len(u),'utc',utc,'test unique',u.is_test.sum(),'clean rows',(~u.is_test).sum())
u=u[~u.is_test]
d=u[u.status=='DELIVERED'].copy(); r=u[u.status=='REFUNDED'].copy()
r['base']=r.order_id.str[:-2]
r=r.merge(d[['order_id','ist','city','gmv']],left_on='base',right_on='order_id',how='left',suffixes=('','_o'))
print('refund unmatched',r.ist_o.isna().sum(),'city diff',(r.city!=r.city_o).sum(),'time same',(r.ist==r.ist_o).mean(),'partial',(r.gmv.abs()<r.gmv_o-0.01).mean())
L=pd.Timestamp('2026-09-28')
d['night']=d.ist.dt.hour<4; s=d[d.ist>=L].copy()
ref=r.groupby('base').gmv.sum().abs(); s['ref']=s.order_id.map(ref).fillna(0)
print('Q1',len(d))
c=s.groupby('city')[['gmv','ref']].sum(); print('Q2',(c.gmv-c.ref).sort_values(ascending=False).round(2))
print('Q3',100*s.night.mean(),s.night.sum(),len(s))
g=s.groupby('night'); print('Q4',g.gmv.mean())
print('Q5',s.dropna(subset=['delivered_minutes']).assign(x=lambda a:a.delivered_minutes<=a.promised_minutes).groupby('night').x.mean()*100)
rc=pd.read_csv('cost_rider_by_hour.csv').set_index('hour').rider_cost_per_order
s['cm']=0.22*(s.gmv-s.discount)+s.delivery_fee-s.ist.dt.hour.map(rc)-7
st=pd.read_csv('stores.csv'); ne=st[st.night_enabled]
nights=(d.ist.max().normalize()-L).days+1
store=len(ne)*nights*2300
print('stores',len(ne),'nights',nights,'last',d.ist.max(),'night orders at disabled',(~s[s.night].store_id.isin(ne.store_id)).sum())
n=s[s.night]; y=s[~s.night]
print('Q6 night',(n.cm.sum()-store)/len(n),'day',y.cm.mean())
print('Q6 with refunds',(n.cm.sum()-0.22*n.ref.sum()-store)/len(n),(y.cm.sum()-0.22*y.ref.sum())/len(y))
sc=ne.city.value_counts()*nights*2300
print('Q7',((n.groupby('city').cm.sum()-sc)/n.city.value_counts()).sort_values())
k=n.customer_id.value_counts(); print('Q8',100*(k>=2).mean(),len(k))
print('Q9',100*g.ref.sum()/g.gmv.sum())
a=pd.read_csv('experiment_assignment.csv'); a['n']=a.customer_id.map(k).fillna(0)
m=a.groupby('experiment_group').n.mean(); print('Q12',m,100*(m.free_delivery/m.control-1))

print('\n===== A. City margin if the fee is restored (estimate from control group) =====')
ctl=n.merge(a[['customer_id','experiment_group']],on='customer_id')
ctl=ctl[ctl.experiment_group=='control']
scale=len(a)/(a.experiment_group=='control').sum()
print(((ctl.groupby('city').cm.sum()*scale-sc)/(ctl.city.value_counts()*scale)).round(2))

print('\n===== B. Do night users order more during the day too? =====')
users=pd.DataFrame(index=a.customer_id)
users['night_user']=users.index.isin(n.customer_id)
day=d[~d.night]
weeks=nights/7
users['before']=day[day.ist<L].customer_id.value_counts().reindex(users.index).fillna(0)/8
users['after']=day[day.ist>=L].customer_id.value_counts().reindex(users.index).fillna(0)/weeks
t=users.groupby('night_user')[['before','after']].mean()
t['change']=t.after-t.before
print(users.night_user.value_counts()); print(t.round(4))
x=users.after-users.before
p=x[users.night_user]; q=x[~users.night_user]
diff=p.mean()-q.mean(); se=(p.var()/len(p)+q.var()/len(q))**0.5
print('difference in change (day orders per week)',round(diff,4),'95% CI',round(diff-1.96*se,4),round(diff+1.96*se,4))
