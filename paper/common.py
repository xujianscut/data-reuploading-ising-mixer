import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8.5,'axes.labelsize':9,
 'axes.titlesize':9,'legend.fontsize':7.8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.7,'lines.linewidth':1.5,
 'lines.markersize':5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6',
 'grid.linewidth':.5,'axes.axisbelow':True,'legend.frameon':False})
BLUE,ORANGE,AQUA,YELLOW,MAG='#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4'
GREY='#777777'
import os
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
OUT=HERE+'figures/'; os.makedirs(OUT,exist_ok=True)
RES=os.path.join(HERE,'..','results')+'/'
