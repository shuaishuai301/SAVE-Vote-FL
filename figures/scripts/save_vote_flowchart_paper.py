"""Draw a text-only SAVE-Vote process diagram with Matplotlib.

Run: python save_flowchart.py
The global update is intentionally described by a label, so that the diagram
does not conflate the paper's direct update with server momentum in the code.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / 'paper_version'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
                     'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(20, 11.45))
ax.set_xlim(0, 20.5)
ax.set_ylim(0, 11.45)
ax.axis('off')
fig.patch.set_facecolor('white')

colors = {'selection': '#EEF2FA', 'client': '#EEF7F5',
          'server': '#FBF4EB', 'ink': '#253044',
          'weight': '#596AA4', 'model': '#258575'}

def panel(x, width, title, color):
    ax.add_patch(FancyBboxPatch((x, .6), width, 9.75,
        boxstyle='round,pad=0.02,rounding_size=0.12',
        facecolor=color, edgecolor='#CBD1D8', linewidth=1, zorder=0))
    ax.text(x+width/2, 9.92, title, ha='center', va='center',
            fontsize=14, fontweight='bold', color=colors['ink'])

panel(.5, 3.75, '1  Adaptive client selection', colors['selection'])
panel(4.55, 3.85, '2  Client-side processing', colors['client'])
panel(8.7, 10.85, '3  Server-side processing', colors['server'])

nodes = {}
TITLE_SIZE = 13.5    # bold block titles (was 10.2-11)
DETAIL_SIZE = 10.7
def box(key, x, y, w, h, title, detail='', fill='white', size=TITLE_SIZE):
    nodes[key] = (x, y, w, h)
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
        boxstyle='round,pad=0.015,rounding_size=0.07', facecolor=fill,
        edgecolor=colors['ink'], linewidth=1.25, zorder=3))
    # Stack title and detail and centre the stack vertically in the box.
    th = (title.count('\n')+1)*0.25
    dh = (detail.count('\n')+1)*0.25 if detail else 0
    gap = 0.14 if detail else 0
    top = y+(th+gap+dh)/2
    ax.text(x, top-th/2, title, ha='center', va='center', linespacing=1.15,
            fontsize=size, fontweight='bold', color=colors['ink'], zorder=4)
    if detail:
        ax.text(x,top-th-gap-dh/2,detail,ha='center',va='center',
                fontsize=DETAIL_SIZE,color=colors['ink'],linespacing=1.6,zorder=4)

def side(key, where):
    x,y,w,h=nodes[key]
    return {'L':(x-w/2,y),'R':(x+w/2,y),
            'T':(x,y+h/2),'B':(x,y-h/2)}[where]

def arrow(points, color=None, dashed=False, width=1.45):
    color=color or colors['ink']
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]], color=color,linewidth=width,
                linestyle='--' if dashed else '-',zorder=2)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>',
        mutation_scale=13, linewidth=width, color=color,
        linestyle='--' if dashed else '-', shrinkA=0,shrinkB=2,zorder=2))

def label(x,y,text,color=None,size=10):
    ax.text(x,y,text,ha='center',va='center',fontsize=size,
            color=color or colors['ink'],zorder=5,
            bbox={'facecolor':'white','edgecolor':'none','pad':2})

box('weights',2.375,8.25,3.1,1.15,'Client selection weights',
    r'$w_{i,t}$  (initialize $w_{i,1}=1$)')
box('prob',2.375,6.15,3.45,1.6,'Marginal participation\nprobabilities',
    'Exploitation + exploration\n'+r'$0\leq p_{i,t}\leq1,\quad\sum_i p_{i,t}=K$')
box('select',2.375,4.1,3.1,1.25,'Dependent rounding',
    r'Select $S_t$ with $|S_t|=K$')
box('global',6.475,8.25,3.15,1.15,'Received global model',
    r'$\boldsymbol{\theta}_t$')
box('local',6.475,4.1,3.15,1.55,'Selected clients:\nlocal training',
    'Private local data\n(benign or backdoor-poisoned)')
box('compress',6.475,1.9,3.15,1.2,'Sign compression',
    r'$\mathbf{s}_i^{(t)}=\mathrm{sign}(\mathbf{g}_i^{(t)})$')
box('upload',10.6,1.9,2.85,1.2,'Uploaded sign vectors',
    r'$\{\mathbf{s}_i^{(t)}:i\in S_t\}$')
box('majority',10.6,5.4,2.85,1.4,'Coordinate-wise\nmajority vote',
    r'$\bar{\mathbf{s}}^{(t)}=\mathrm{sign}(\sum_{i\in S_t}\mathbf{s}_i^{(t)})$')
box('model',10.6,8.25,2.85,1.15,'Global model update',
    r'Use $\bar{\mathbf{s}}^{(t)}$ to obtain $\boldsymbol{\theta}_{t+1}$')
box('agreement',14.05,6.7,2.85,1.25,'Sign agreement',
    'Compare '+r'$\mathbf{s}_i^{(t)}$'+' with '+r'$\bar{\mathbf{s}}^{(t)}$'+'\n'+r'$\mathrm{acc}_{i,t}$')
box('divergence',14.05,3.65,2.85,1.75,'Divergence-mask\nanalysis',
    'Adjacent sign changes\nSliding-window density\nDivergence concentration '+r'$c_{i,t}$')
box('reward',17.65,5.4,3.2,1.4,'Sign-domain reward',
    r'$a_{i,t}=\mathrm{acc}_{i,t}[1-\sigma(\lambda(c_{i,t}-\tau))]$',
    fill='white')
box('correct',17.65,3.35,3.2,1.2,'Importance correction',
    r'$\hat{a}_{i,t}=1-\frac{1-a_{i,t}}{\max(p_{i,t},\epsilon)}$')
box('update',17.65,1.4,3.2,1.25,'Exponential-weight update',
    r'$w_{i,t+1}=w_{i,t}\exp(\eta\hat{a}_{i,t})$')

arrow([side('weights','B'),side('prob','T')])
arrow([side('prob','B'),side('select','T')])
arrow([side('select','R'),side('local','L')])
label(4.39,4.43,r'$S_t$')
arrow([side('global','B'),side('local','T')],colors['model'])
label(6.475,6.0,'Global model broadcast',colors['model'])
arrow([side('local','B'),side('compress','T')])
arrow([side('compress','R'),side('upload','L')])
label(8.6,2.26,'Sign upload')
arrow([side('upload','T'),side('majority','B')])
arrow([side('majority','T'),side('model','B')])
arrow([side('majority','R'),(12.3,5.4),(12.3,6.7),side('agreement','L')])
arrow([side('upload','R'),(12.3,1.9),(12.3,3.65),side('divergence','L')])
arrow([side('agreement','R'),(15.75,6.7),(15.75,5.67),(16.05,5.67)])
arrow([side('divergence','R'),(15.75,3.65),(15.75,5.13),(16.05,5.13)])
arrow([side('reward','B'),side('correct','T')])
arrow([side('correct','B'),side('update','T')])
# Previous marginal participation probabilities are an additional input.
arrow([side('prob','L'),(.25,6.15),(.25,.25),(19.7,.25),
       (19.7,3.35),side('correct','R')],colors['weight'],dashed=True,width=1.1)
label(9.4,.25,r'Current-round marginal participation probabilities $p_{i,t}$',
      colors['weight'])
# Weight feedback affects client selection in the NEXT round, not vote weights.
weights_left = side('weights','L')
arrow([side('update','R'),(20.0,1.4),(20.0,11.1),
       (.25,11.1),(.25,weights_left[1]),weights_left],
      colors['weight'],width=1.65)
label(11.0,11.1,r'Updated client selection weights $\mathbf{w}_{t+1}$  →  selection in round $t+1$',
      colors['weight'],11.5)
# Model feedback keeps training and selection as separate paths.
arrow([side('model','T'),(10.6,9.25),(6.475,9.25),side('global','T')],
      colors['model'],width=1.65)
label(8.55,9.25,r'Next round: $\boldsymbol{\theta}_{t+1}$',colors['model'])
fig.subplots_adjust(left=.012,right=.988,bottom=.015,top=.985)
for extension in ('png','pdf','svg'):
    fig.savefig(OUT/f'save_vote_framework.{extension}',dpi=220,
                bbox_inches='tight',pad_inches=.14)
plt.close(fig)
print('Created PNG, PDF and SVG flowcharts.')
