"""Draw a publication-oriented FL backdoor schematic using Python only.

Run: python draw_backdoor_attack.py --output-dir .
Dependencies: numpy, matplotlib, pillow
The digit is drawn procedurally, NOT sampled from MNIST. No generative AI is used.
Optional: --image path/to/28x28_digit_5.png replaces the schematic digit.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

INK = '#161616'
GRAY = INK
BLUE = '#4F7296'
RED = '#B85450'
GREEN = '#82B366'
LIGHT_GREEN = '#D5E8D4'
LIGHT_BLUE = '#FFFFFF'
LIGHT_RED = '#F8CECC'
LIGHT_GRAY = '#F7F7F7'


def example_digit(image_path=None):
    if image_path:
        im = Image.open(image_path).convert('L')
        if im.size != (28, 28):
            raise ValueError('Provide a 28 x 28 grayscale digit-5 image.')
        return np.asarray(im, dtype=float) / 255
    # An illustrative handwritten 5 on a 28x28 canvas, rasterized at 8x.
    scale = 8
    canvas = Image.new('L', (28*scale, 28*scale), 0)
    draw = ImageDraw.Draw(canvas)
    points = [(21,5),(11,5),(8,6),(7,12),(12,11),(17,12),
              (20,15),(20,19),(18,22),(14,24),(9,23),(6,21)]
    draw.line([(int(x*scale),int(y*scale)) for x,y in points],
              fill=255, width=3*scale, joint='curve')
    for x,y in points:
        r=1.5*scale
        draw.ellipse((x*scale-r,y*scale-r,x*scale+r,y*scale+r),fill=255)
    return np.asarray(canvas.resize((28,28),Image.Resampling.LANCZOS),dtype=float)/255


def trigger_image(clean, size=7):
    poisoned=clean.copy()
    rows, cols=np.indices((size,size))
    pattern=((rows+cols)%2==0).astype(float)
    poisoned[-size:,-size:]=pattern
    return poisoned


def build_figure(output_dir, image_path=None):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                         'pdf.fonttype':42,'ps.fonttype':42,
                         'svg.fonttype':'none','axes.unicode_minus':False})
    fig=plt.figure(figsize=(12.95,3.35),facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,12.95),ylim=(0,3.35))
    ax.set_aspect('equal')
    ax.axis('off')
    clean=example_digit(image_path)
    poisoned=trigger_image(clean)

    def text(x,y,s,size=9,color=INK,weight='normal',ha='center',va='center',**kw):
        return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,
                       ha=ha,va=va,linespacing=1.15,**kw)

    def box(x,y,w,h,title,detail='',fill='white',rounded=True,
            edge='#606060',title_color=INK):
        patch_cls = FancyBboxPatch if rounded else Rectangle
        if rounded:
            patch = patch_cls((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.07',
                              facecolor=fill,edgecolor=edge,linewidth=.75,zorder=2)
        else:
            patch = patch_cls((x,y),w,h,facecolor=fill,edgecolor=edge,
                              linewidth=.75,zorder=2)
        ax.add_patch(patch)
        if detail:
            text(x+w/2,y+h*.65,title,size=9.3,weight='bold',color=title_color,zorder=4)
            text(x+w/2,y+h*.29,detail,size=7.7,color=INK,zorder=4)
        else:
            text(x+w/2,y+h/2,title,size=9.5,weight='bold',zorder=4)

    def arrow(a,b,rad=0,lw=.8,dashed=False):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,
                                    linewidth=lw,color=INK,
                                    shrinkA=0,shrinkB=0,
                                    connectionstyle=f'arc3,rad={rad}',
                                    linestyle='--' if dashed else '-',zorder=1))

    def digit(x,y,size,arr,outline=INK,mark=False):
        ax.imshow(arr,cmap='gray',vmin=0,vmax=1,interpolation='nearest',
                  extent=(x,x+size,y,y+size),zorder=2)
        ax.add_patch(Rectangle((x,y),size,size,fill=False,edgecolor=outline,linewidth=.7,zorder=3))
        if mark:
            ax.add_patch(Rectangle((x+size*.75,y),size*.25,size*.25,
                                  fill=False,edgecolor=outline,linewidth=.8,zorder=4))

    def trigger_patch(x,y,size):
        pattern=poisoned[-7:,-7:]
        ax.imshow(pattern,cmap='gray',vmin=0,vmax=1,interpolation='nearest',
                  extent=(x,x+size,y,y+size),zorder=3)
        ax.add_patch(Rectangle((x,y),size,size,fill=False,edgecolor=INK,
                               linewidth=.65,zorder=4))

    # Local sample branches into a clean route and a poisoned route.
    digit(.45,2.05,.82,clean)
    text(.86,3.18,'Clean sample',size=8.4,weight='bold')
    text(.86,2.99,r'label $y=5$',size=7.4,color=GRAY)

    arrow((1.34,2.47),(4.16,2.47))
    text(2.75,2.61,'clean local data',size=7.4,color=GRAY)

    text(1.62,1.31,'Add trigger',size=8.8,weight='bold')
    trigger_patch(2.08,1.21,.20)
    text(1.77,.84,r'relabel $\rightarrow 7$',size=7.7,color=GRAY)
    ax.plot([.86,.86],[2.02,1.045],color=INK,linewidth=.8,zorder=1)
    arrow((.86,1.045),(2.68,1.045))
    digit(2.72,.71,.81,poisoned,RED,True)
    text(3.13,.50,'Poisoned sample',size=8.0,weight='bold',color=RED)
    text(3.13,.28,r'label: $y_{\mathrm{tar}}=7$',size=7.4,color=RED)

    # Benign and malicious client updates meet at one aggregation server.
    box(4.20,2.08,1.82,.78,'Benign clients','train on clean data',
        fill=LIGHT_GREEN,edge=GREEN,title_color=INK)
    box(4.20,.65,1.82,.78,'Malicious clients','train on clean + poisoned data',
        fill=LIGHT_RED,edge=RED,title_color=INK)
    arrow((3.56,1.045),(4.16,1.045))

    ax.plot([6.02,6.25],[2.47,2.47],color=INK,linewidth=.8,zorder=1)
    ax.plot([6.02,6.25],[1.04,1.04],color=INK,linewidth=.8,zorder=1)
    ax.plot([6.25,6.25],[1.04,2.47],color=INK,linewidth=.8,zorder=1)
    box(7.55,1.20,1.42,1.18,'Global model',r'$f_{\theta}$')
    arrow((6.25,1.79),(7.51,1.79))
    text(6.88,1.99,'Federated aggregation',size=6.8,color=GRAY)

    # The same learned model retains clean behavior and reacts to the trigger.
    box(10.80,2.10,1.88,.80,'Prediction: 5','Original class',rounded=True,
        fill=LIGHT_GREEN,edge=GREEN,title_color=INK)
    box(10.80,.54,1.88,.80,'Prediction: 7',"Attacker's target class",rounded=True,
        fill=LIGHT_RED,edge=RED,title_color=INK)
    ax.plot([8.97,9.25],[1.79,1.79],color=INK,linewidth=.8,zorder=1)
    ax.plot([9.25,9.25],[.94,2.50],color=INK,linewidth=.8,zorder=1)
    arrow((9.25,2.50),(10.76,2.50))
    arrow((9.25,.94),(10.76,.94))
    text(10.02,2.69,'For clean inputs',size=7.2)
    text(10.02,1.13,'For triggered inputs',size=7.2)

    # Structural checks only; this graphic is a schematic, not a trained model.
    assert clean.shape==(28,28)
    assert np.array_equal(clean[:21,:],poisoned[:21,:])
    assert np.array_equal(clean[21:,:21],poisoned[21:,:21])
    expected=((np.indices((7,7)).sum(axis=0)%2)==0).astype(float)
    assert np.array_equal(poisoned[21:,21:],expected)
    for suffix in ('png','pdf','svg'):
        fig.savefig(output_dir/f'fl_backdoor_attack.{suffix}',dpi=300,
                    facecolor='white',bbox_inches=None)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--image',type=Path,default=None,
                        help='Optional 28x28 digit-5 image; white digit on black background.')
    args=parser.parse_args()
    build_figure(args.output_dir,args.image)
