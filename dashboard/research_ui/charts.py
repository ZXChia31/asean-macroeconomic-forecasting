"""Publication-oriented charts from checked tables; no synthetic demonstration data."""
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype']=42
from matplotlib.ticker import MaxNLocator
import numpy as np
from .data import REP, config_name
NAVY='#14243C'; BLUE='#32649A'; TEAL='#23867B'; ORANGE='#C47127'; PURPLE='#73639F'; GREY='#64748B'; GOLD='#B49A64'
COLORS={'annual_native':GREY,'annual':BLUE,'carry_forward':TEAL,'linear_interpolation':ORANGE,'institutional':PURPLE}
def axis(width=8,height=3.6):
    fig,ax=plt.subplots(figsize=(width,height),layout='constrained')
    fig.patch.set_facecolor('white');ax.set_facecolor('white')
    for s in ['top','right']:ax.spines[s].set_visible(False)
    for s in ['left','bottom']:ax.spines[s].set_color('#C4CFDA')
    ax.tick_params(colors=NAVY,labelsize=9)
    ax.grid(axis='y',color='#E6EBF0',linewidth=.7);ax.set_axisbelow(True)
    return fig,ax
def png(fig):
    b=io.BytesIO();fig.savefig(b,format='png',dpi=300,bbox_inches='tight',facecolor='white');return b.getvalue()
def pdf(fig):
    b=io.BytesIO();fig.savefig(b,format='pdf',bbox_inches='tight',facecolor='white');return b.getvalue()
def ranked(df,label,value,xlabel,colors=None,limit=None):
    mask=df[value].notna().to_numpy()
    q=df.loc[mask].copy()
    if colors is not None:
        colors=np.asarray(colors)[mask].tolist()
    if limit:
        q=q.head(limit)
        if colors is not None: colors=colors[:limit]
    if q.empty: raise ValueError('No supported data to plot')
    fig,ax=axis(8,max(2.5,len(q)*.32+1))
    y=np.arange(len(q))
    bars=ax.barh(y,q[value].astype(float),color=colors if colors is not None else BLUE,height=.61)
    ax.bar_label(bars,fmt='%.3f',padding=3,color=NAVY,fontsize=8)
    ax.set_yticks(y,labels=q[label].astype(str));ax.invert_yaxis()
    ax.set_xlabel(xlabel,color=NAVY);ax.axvline(0,color='#91A2B4',lw=.8)
    ax.grid(False);ax.grid(axis='x',color='#E6EBF0',linewidth=.7)
    ax.margins(x=.22)
    return fig
def forecast(q,selected_year=None):
    q=q.sort_values('target_year');fig,ax=axis()
    ax.plot(q.target_year,q.observed_target,label='Observed annual outcome',color='#263445',marker='o',ms=3,lw=2)
    ax.plot(q.target_year,q.prediction,label='Archived annual forecast',color=COLORS[q.representation.iloc[0]],marker='s',ms=3,lw=1.7,linestyle='--')
    if selected_year is not None:
        ax.axvline(selected_year,color='#B49A64',lw=1.15,alpha=.9)
    ax.axhline(0,color='#CBD5E1',lw=.8);ax.set_ylabel('Annual rate (%)',color=NAVY)
    ax.set_xlabel('Target year');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=8)
    return fig
def line(q,x,y,ylabel,xlabel,color=BLUE,zero=False):
    fig,ax=axis();q=q.sort_values(x)
    ax.plot(q[x],q[y],color=color,marker='o',ms=4,lw=1.7)
    if zero:ax.axhline(0,color=GREY,lw=.9)
    ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);return fig
