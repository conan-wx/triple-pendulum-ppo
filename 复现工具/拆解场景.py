"""Blender 暗棚镜头：实际起摆轨迹，以及独立的机构分解示意。

blender -b -t 4 -P 复现工具/拆解场景.py -- --shot 起摆 --out /tmp/三阶摆暗棚/起摆
blender -b -t 4 -P 复现工具/拆解场景.py -- --shot 拆解 --out /tmp/三阶摆暗棚/拆解
blender -b -t 4 -P 复现工具/拆解场景.py -- --shot 末推 --out /tmp/三阶摆暗棚/末推
blender -b -t 4 -P 复现工具/拆解场景.py -- --shot 封面 --out /tmp/三阶摆暗棚/封面

分解示意仅用于解释关节和驱动位置；不作为实物图纸使用。
"""
import argparse, csv, gzip, json, math, sys
from bisect import bisect_right
from pathlib import Path
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

p=argparse.ArgumentParser()
p.add_argument('--shot', choices=['封面','拆解','起摆','末推','对照','全程','受推','四推'], required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--begin',type=int,default=0)
p.add_argument('--end',type=int)
p.add_argument('--pct',type=int,default=100)
p.add_argument('--coordinates-only',action='store_true')
p.add_argument('--blend',type=Path,help='把首帧另存为可编辑 .blend 场景')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
repo = Path(__file__).resolve().parents[1]
with gzip.open(repo/'试验记录/外力扰动/五次推力逐步记录.csv.gz','rt',encoding='utf-8-sig',newline='') as fp:
    rows=[tuple(float(r[k]) for k in ('time_s','x_m','q1_rad','q2_rad','q3_rad','external_force_n')) for r in csv.DictReader(fp)]
ts=[r[0] for r in rows]

bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='BLENDER_WORKBENCH';s.render.fps=24
s.render.resolution_x=1920;s.render.resolution_y=1080;s.render.resolution_percentage=a.pct
s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=95
s.view_settings.view_transform='Standard';s.display.render_aa='FXAA'
sh=s.display.shading
sh.light='STUDIO';sh.studio_light='rim.sl'
sh.color_type='MATERIAL';sh.show_shadows=False;sh.show_specular_highlight=True
sh.show_cavity=True;sh.cavity_type='SCREEN';sh.curvature_ridge_factor=.56;sh.curvature_valley_factor=.82
sh.background_type='WORLD'
s.world=bpy.data.worlds.new('暗棚');s.world.color=(.010,.015,.036)
def mat(name,rgb,metal=.25,rough=.36):
    m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1);m.metallic=metal;m.roughness=rough;return m
ink=mat('蓝黑',(.011,.022,.045))
black=mat('烤漆',(.038,.078,.132))
grey=mat('短丝纹钢',(.21,.34,.43),.60)
chrome=mat('镀铬',(.59,.76,.83),.73,.22)
navy=mat('暗青',(.006,.085,.131),.1)
cyan=mat('冰蓝',(.008,.55,.83),.20)
hot=mat('橙',(.91,.23,.018),.11)
white=mat('雪白',(.63,.85,.88),.32)
dim=mat('刻度蓝',(.016,.046,.088),.10,.5)
line=mat('细分网格',(.010,.026,.057),0,.68)
shadow=mat('暗棚地坪',(.006,.011,.022),0,.72)
def setmat(o,n,m):
    o.name=n;o.data.materials.append(m);return o
def box(n,P,W,m,b=.0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=P);o=setmat(bpy.context.object,n,m)
    for v in o.data.vertices:
        for i in range(3): v.co[i]*=W[i]
    if b:
        q=o.modifiers.new('倒角','BEVEL');q.width=b;q.segments=2
        o.modifiers.new('法线','WEIGHTED_NORMAL')
    return o
def cylinder(n,A,B,r,m,verts=20):
    A,B=Vector(A),Vector(B);ray=B-A
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts,radius=r,depth=ray.length,location=(A+B)*.5)
    o=setmat(bpy.context.object,n,m);o.rotation_euler=ray.to_track_quat('Z','Y').to_euler()
    for poly in o.data.polygons:poly.use_smooth=len(poly.vertices)==4
    return o
def cone(n,A,B,r,m):
    A,B=Vector(A),Vector(B);ray=B-A
    bpy.ops.mesh.primitive_cone_add(vertices=24,radius1=r,radius2=0,depth=ray.length,location=(A+B)*.5)
    o=setmat(bpy.context.object,n,m);o.rotation_euler=ray.to_track_quat('Z','Y').to_euler();return o
def empty(n):
    o=bpy.data.objects.new(n,None);s.collection.objects.link(o);return o
def attached(o,parent):o.parent=parent;return o
def drum(n,z,y,w,r,m):
    return cylinder(n,(0,y-w/2,z),(0,y+w/2,z),r,m,28)
# Raised gantry; no opaque base in the chain sweep.
box('地坪',(0,0,-.915),(150,150,.06),shadow)
for i in range(-20,21):
    j=i*.16;bold=(i%5==0);m=dim if bold else line;w=.0028 if bold else .0014
    box('地网格X',(0,j,-.884),(6.41,w,.001),m)
    box('地网格Y',(j,0,-.884),(w,6.41,.001),m)
for x in (-.85,.85):
    box('台脚',(x,.16,-.86),(.19,.31,.05),black,.013)
    box('短立柱',(x,.18,-.44),(.043,.055,.811),grey,.004)
    box('立柱前缘',(x,.151,-.44),(.004,.004,.77),navy)
    box('侧限位',(x,.085,.085),(.095,.24,.11),black,.009)
    box('限位面',(x,-.037,.085),(.034,.003,.068),hot,.002)
    box('顶部限位',(x,.024,.149),(.050,.075,.03),ink,.004)
box('导轨骨架',(0,.102,.053),(1.746,.191,.082),ink,.007)
for y in (.04,.180):
    cylinder('导轨圆轴',(-.834,y,.099),(.834,y,.099),.0085,chrome,28)
box('沿轨标线',(0,.003,.048),(1.68,.002,.004),cyan)
box('刻度条',(0,.001,.029),(1.65,.003,.019),navy)
for i in range(-40,41):
    h=.012 if i%5==0 else .006
    box('刻痕',(i*.020,-.001,.026+h/2),(.0015,.0015,h),chrome if i%5==0 else dim)
box('驱动盒',(-.914,.135,.053),(.129,.157,.127),black,.010)
for j in range(7):
    box('驱动盒散热筋',(-.968+j*.017,.074,.052),(.0045,.035,.099),grey,.001)
box('带条',(0,.11,.098),(1.59,.018,.008),navy)
box('后梁',(0,.184,-.655),(1.65,.035,.033),black,.004)

cart=empty('沿轨小车')
attached(box('小车壳',(0,.095,-.045),(.182,.225,.067),grey,.010),cart)
attached(box('小车面板',(0,.087,-.020),(.191,.215,.021),black,.003),cart)
attached(box('前标识',(0,-.022,-.039),(.167,.003,.010),cyan,.0015),cart)
attached(box('基部轴座',(0,-.037,-.008),(.084,.080,.081),black,.008),cart)
attached(drum('首轴',0,-.082,.078,.026,chrome),cart)
for x in (-.063,.063):
    for y in (.029,.151):
        attached(cylinder('面板螺丝',(x,y,-.01),(x,y,-.005),.007,ink,12),cart)
rods=[];flanges=[];L=(.34,.28,.22)
for i,(l,accent) in enumerate(zip(L,(cyan,hot,white))):
    r=empty('杆 %d'%(i+1));rods.append(r)
    width=(.040,.033,.026)[i]
    attached(box('定长骨架',(0,0,l/2),(width,.020,l),black,.009),r)
    for x in (-width*.37,width*.37):
        attached(box('杆上边缘',(x,-.0104,l/2),(.005,.005,l*.80),accent,.0025),r)
    for z in (.034,l-.036):
        attached(box('连接桥',(0,-.011,z),(width*.75,.004,.015),accent,.001),r)
    attached(drum('杆耳',0,.0,.020,width*.7,accent),r)
    attached(drum('杆耳',l,.0,.020,width*.64,accent),r)
    f=attached(empty('轴承和盖片'),r);flanges.append(f)
    attached(drum('后侧轴套',0,.009,.026,width*.60,grey),r)
    attached(drum('轴承外圈',0,-.013,.020,width*.66,chrome),f)
    attached(drum('内环',0,-.024,.0035,width*.48,black),f)
    attached(drum('止推片',0,-.026,.004,width*.31,accent),f)
    attached(drum('螺栓孔',0,-.029,.004,width*.16,ink),f)
attached(drum('末端圆头',L[-1],-.011,.006,.017,hot),rods[-1])

def sample(t):
    i=max(0,min(bisect_right(ts,t)-1,len(ts)-2))
    f=max(0,min(1,(t-ts[i])/(ts[i+1]-ts[i])))
    return [x+(y-x)*f for x,y in zip(rows[i][1:],rows[i+1][1:])]
def points(t):
    x,q1,q2,q3,_=sample(t);z=.188;phi=0;out=[Vector((x,-.104,z))]
    for angle,l in zip((q1,q2,q3),L):
        phi+=angle;x+=l*math.sin(phi);z+=l*math.cos(phi)
        out.append(Vector((x,-.104,z)))
    return out
def pose(t,explode=0):
    x,q1,q2,q3,_=sample(t);cart.location=(x,0,.188);z=.188;phi=0
    for i,(r,ang,l,f) in enumerate(zip(rods,(q1,q2,q3),L,flanges)):
        phi+=ang;r.location=(x,-.106-.016*i-explode*.037*(i+1),z+explode*.054*i)
        r.rotation_euler=(0,phi,0);f.location.y=-explode*(.086-.014*i)
        x+=l*math.sin(phi);z+=l*math.cos(phi)
trailcurve=bpy.data.curves.new('末端轨迹','CURVE');trailcurve.dimensions='3D';trailcurve.resolution_u=1;trailcurve.bevel_depth=.0024;trailcurve.bevel_resolution=2
seq=trailcurve.splines.new('POLY');seq.points.add(34)
trail=bpy.data.objects.new('最近 0.30 秒末端轨迹',trailcurve);s.collection.objects.link(trail);trail.data.materials.append(hot)
def path(t,visible):
    trail.hide_render=not visible
    for i,p in enumerate(seq.points):
        xyz=points(max(0,t-.30+.3*i/34))[-1];xyz.y-=.051
        p.co=(*xyz,1);p.radius=.14+.86*i/34
force_anchor=empty('外加力（方向示意）')
attached(cylinder('箭杆',(0,0,0),(.18,0,0),.007,hot),force_anchor)
attached(cone('箭头',(.16,0,0),(.22,0,0),.024,hot),force_anchor)
def arrow(t):
    x,*_,f=sample(t)
    force_anchor.rotation_euler.z=0 if f>=0 else math.pi
    force_anchor.location=(x-.26 if f>=0 else x+.26,-.28,.224)
    for o in force_anchor.children:o.hide_render=(abs(f)<1)
bpy.ops.object.camera_add();cam=bpy.context.object;cam.name='暗棚相机';s.camera=cam
cam.data.type='PERSP';cam.data.clip_start=.02;cam.data.clip_end=100;cam.data.lens=53
def lens(aim,az,el,d,lens):
    aim=Vector(aim);az,el=map(math.radians,(az,el));v=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))
    cam.location=aim+v*d;cam.rotation_euler=(-v).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens
def ease(x):
    x=max(0,min(1,x));return x*x*(3-2*x)
limits={'封面':1,'拆解':48,'起摆':48,'末推':60,'对照':1,'全程':132,'受推':52,'四推':164}
a.out.mkdir(parents=True,exist_ok=True)
for n in range(a.begin,min(a.end if a.end is not None else limits[a.shot],limits[a.shot])):
    g=n/max(1,limits[a.shot]-1)
    if a.shot=='封面':
        t=2.53;pose(t);path(t,True);arrow(0)
        lens((-.51,-.08,.09),-22,10,3.67,46)
    elif a.shot=='拆解':
        t=5.9;pose(t,.96*ease(g*1.35));path(t,False);arrow(0)
        lens((-.36,-.08,.705),-42-10*g,13+5*g,2.83-.17*g,45)
    elif a.shot=='起摆':
        t=2.12+n/48;pose(t);path(t,True);arrow(0)
        lens((-.05,-.07,.18+.31*ease((t-2.32)/.68)),-30+48*ease(g),9-4*g,3.50-.26*g,48)
    elif a.shot=='末推':
        t=18.90+n/30;pose(t);path(t,False);arrow(t)
        lens((-.18,-.06,.54),-7-19*g,4.5,2.83-.22*g,47)
    elif a.shot=='全程':
        t=n/24;pose(t);path(t,1.60<t<3.25);arrow(t)
        if t<1.39:
            lens((-.20,-.045,.124-.103*ease((t-1.00)/.26)),-25+8*ease(t/1.39),7,3.94,50)
        elif t<2.17:
            lens((-.04,-.03,-.05),18+10*ease((t-1.39)/.78),8,3.17,45)
        elif t<3.09:
            lens((-.13,-.06,.205+.24*ease((t-2.44)/.56)),-25+28*ease((t-2.17)/.92),6,3.56,48)
        else:
            lens((-.19,-.08,.53),7-18*ease((t-3.09)/2.4),4,2.92-.20*ease((t-3.09)/2.4),48)
    elif a.shot=='受推':
        t=18.85+n/24;pose(t);path(t,False);arrow(t)
        lens((-.21,-.06,.52),-16,4.8,2.94,47)
    elif a.shot=='四推':
        pivot=(7,10,13,16)[n//41];t=pivot-.22+(n%41)/24
        pose(t);path(t,False);arrow(t)
        lens((-.14,-.06,.52),-15 if n//41%2==0 else 12,5.2,2.94,47)
    else:
        t=0;pose(t);path(t,False);arrow(0)
        lens((-.51,-.08,.12),-20,9,3.87,46)
    bpy.context.view_layer.update()
    if a.blend and n==a.begin:
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type=='VIEW_3D':
                    space=area.spaces.active;space.region_3d.view_perspective='CAMERA'
                    space.overlay.show_overlays=False;space.shading.type='SOLID';space.shading.color_type='MATERIAL'
                    space.shading.light='STUDIO';space.shading.studio_light='rim.sl';space.shading.background_type='WORLD'
        bpy.context.preferences.filepaths.save_version=0
        s['仿真时刻（秒）']=round(t,6)
        s['拍摄段落']=a.shot
        s['用途']='作品分镜示意；台架轮廓不用于加工。杆长与位置来自公开 MuJoCo 仿真。'
        a.blend.parent.mkdir(exist_ok=True,parents=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(a.blend.resolve()),compress=True)
    w=round(1920*a.pct/100);h=round(1080*a.pct/100)
    def project(v):
        px=world_to_camera_view(s,cam,v)
        return [round(px.x*w,1),round((1-px.y)*h,1)]
    locations=[o.matrix_world.translation for o in rods]
    locations.append(rods[-1].matrix_world@Vector((0,0,L[-1])))
    q={name:project(v) for name,v in zip(('小车','根转轴','二轴','三轴','杆尖','力尾','力头'),
        [cart.matrix_world@Vector((0,-.024,-.040)),*locations,
         force_anchor.matrix_world.translation,force_anchor.matrix_world@Vector((.22,0,0))])}
    q.update({'时间':round(t,6),'外力':sample(t)[-1],'分辨率':[w,h]})
    (a.out/('相机坐标-%04d.json'%n)).write_text(json.dumps(q,ensure_ascii=False),encoding='utf-8')
    file=a.out/('%04d.jpg'%n)
    if not a.coordinates_only and not file.is_file():
        s.render.filepath=str(file.resolve())
        bpy.ops.render.render(write_still=True)
