"""读入 MuJoCo 的小车位置和关节角，从四个机位回放三杆运动。

blender -b -t 6 -P 复现工具/作品场景.py -- --shot 起摆 --out /tmp/机位/起摆
blender -b -P 复现工具/作品场景.py -- --shot 关节 --out /tmp/印样

轨迹 100 Hz；24 fps 成片在相邻记录间线性插值，不插值包角。展示用机架、材质、
轴套和电机外观不是实物测绘。不改变仿真的三个节距。单帧/片段可用 --begin --end。
"""
import argparse, csv, gzip, math, os, sys
from bisect import bisect_right
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--shot', choices=['结构','起摆','连推','末推','关节','封面'], required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--csv', type=Path, default=ROOT/'试验记录/外力扰动/五次推力逐步记录.csv.gz')
p.add_argument('--begin',type=int,default=0)
p.add_argument('--end',type=int,help='止帧，不包含')
p.add_argument('--pct',type=int,default=100)
p.add_argument('--aa',choices=['OFF','FXAA','5','8','11','16','32'],default='FXAA')
p.add_argument('--blend',type=Path,help='保存此机位的可编辑 Blender 场景，含逐帧位置和转角关键帧')
p.add_argument('--scene-only',action='store_true',help='只导出场景，不渲染 JPEG')
p.add_argument('--studio',action='store_true',help='用 Cycles 摄影棚灯光渲染，包括封面和轴承特写')
p.add_argument('--samples',type=int,default=12)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
with gzip.open(a.csv,'rt',newline='',encoding='utf-8-sig') as io:
    data=[tuple(float(r[k]) for k in ('time_s','x_m','q1_rad','q2_rad','q3_rad')) for r in csv.DictReader(io)]
ts=[r[0] for r in data]
def state(t):
    i=max(0,min(bisect_right(ts,t)-1,len(ts)-2))
    w=max(0,min(1.,(t-ts[i])/(ts[i+1]-ts[i])))
    return [x+(y-x)*w for x,y in zip(data[i][1:],data[i+1][1:])]

bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='BLENDER_WORKBENCH'
s.render.resolution_x=1920;s.render.resolution_y=1080;s.render.resolution_percentage=a.pct
s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=94
s.display.render_aa=a.aa;s.render.fps=24
sh=s.display.shading
sh.light='STUDIO';sh.studio_light='paint.sl';sh.studiolight_rotate_z=math.radians(22)
sh.color_type='MATERIAL';sh.show_shadows=True;sh.shadow_intensity=.43
sh.show_cavity=True;sh.cavity_type='SCREEN';sh.curvature_ridge_factor=.50;sh.curvature_valley_factor=.48
sh.show_specular_highlight=True
sh.background_type='WORLD'
s.world=bpy.data.worlds.new('摄影棚');s.world.color=(.69,.73,.74)
s.view_settings.view_transform='Standard'
def m(name,col,metal=.0,rough=.38):
    z=bpy.data.materials.new(name);z.diffuse_color=(*col,1);z.metallic=metal;z.roughness=rough;return z
steel=m('玻砂铝',(.52,.62,.66),.65,.3)
bright=m('车削亮面',(.75,.83,.86),.55,.22)
black=m('发黑钢',(.042,.058,.071),.50,.35)
teal=m('蓝绿阳极',(.035,.255,.276),.43,.34)
orange=m('琥珀橙',(.80,.195,.047),.35,.32)
ivory=m('瓷白',(.76,.79,.76),.31,.4)
dark=m('导轨墨灰',(.074,.096,.106),.48,.35)
rubber=m('聚氨酯',(.032,.042,.045),.05,.66)
floor=m('灰白无缝背景',(.68,.73,.73),.02,.77)
scale=m('刻线',(.37,.44,.45),.2,.5)
def geom(o,n,mat):
    o.name=n;o.data.materials.append(mat);return o
def box(n,pt,dim,mat,b=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=pt);o=geom(bpy.context.object,n,mat)
    # Apply dimensions directly to the mesh so bevel width is in metres.
    for v in o.data.vertices:
        for i in range(3):v.co[i]*=dim[i]
    if b:
        mod=o.modifiers.new('倒角','BEVEL');mod.width=b;mod.segments=2
        mod=o.modifiers.new('平面法线','WEIGHTED_NORMAL')
    return o
def tube(n,A,B,r,mat,verts=28):
    A,B=Vector(A),Vector(B);v=B-A
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts,radius=r,depth=v.length,location=(A+B)/2)
    o=geom(bpy.context.object,n,mat);o.rotation_euler=v.to_track_quat('Z','Y').to_euler()
    for f in o.data.polygons:f.use_smooth=(len(f.vertices)==4)
    return o
def drum(n,x,y,z,r,w,mat):
    return tube(n,(x,y-w/2,z),(x,y+w/2,z),r,mat)
def empty(n,pos):
    o=bpy.data.objects.new(n,None);s.collection.objects.link(o);o.location=pos;return o
def parent(o,par):o.parent=par;return o
# Tall trestle leaves the freely hanging .84 m chain clear of the floor.
box('影棚地坪',(0,0,-.875),(220,220,.10),floor)
for x in (-.81,.81):
    for y in (.085,.31):
        box('减振脚',(x,y,-.80),(.125,.115,.046),rubber,.009)
        box('方管立脚',(x,y,-.388),(.047,.049,.787),steel,.004)
        box('立脚槽口',(x,y-.025,-.388),(.015,.003,.768),dark,.001)
    box('脚架横梁',(x,.2,-.762),(.072,.33,.053),dark,.005)
    box('端座',(x,.115,.091),(.094,.29,.104),teal,.009)
    for yf in (-.024,.246):
        drum('安装孔',x,yf,.095,.015,.007,black)
        drum('沉头螺栓',x,yf-.003,.095,.007,.009,bright)
    for zz in (-.713,-.57):
        drum('立脚内六角',x,.058,zz,.008,.006,black)
box('后部下拉梁',(0,.305,-.65),(1.66,.033,.035),steel,.003)
# X bracing behind the rod plane.
for x in (-.78,.78):
    tube('后斜撑',(x,.30,-.64),(-x,.30,-.27),.008,steel,12)
for y in (.05,.20):
    box('黑色型材',(0,y,.015),(1.73,.072,.087),dark,.006)
    for dz in (-.019,.019):
        box('型材装饰沟',(0,y-.036,.015+dz),(1.70,.002,.003),steel)
    tube('直线导轨',(-.831,y,.086),(.831,y,.086),.0095,bright)
# Tooth belt motor carriage with rails at rear of pendulum.
box('同步带上边',(0,.134,.082),(1.64,.016,.006),rubber,.002)
box('同步带下边',(0,.134,.049),(1.64,.016,.006),rubber,.002)
box('驱动侧基座',(-.902,.146,.004),(.116,.16,.099),black,.008)
for j in range(6):
    box('电机散热筋',(-.95+j*.017,.155,-.017),(.007,.179,.073),dark,.003)
for x in (-.84,.84):
    drum('端轮',x,.133,.065,.027,.031,bright)
    drum('带轮凸缘',x,.110,.065,.029,.004,black)
    box('撞块',(x,.016,.142),(.034,.082,.066),rubber,.006)
# Ruler. Marks every .02 m; longer marks at .10 m, centre index orange.
box('游标底色',(0,.008,.008),(1.48,.004,.043),ivory,.002)
for i in range(-36,37):
    h=.021 if i%5==0 else .009
    box('尺线',(i*.02,.004,.022-h/2),(.0018,.004,h),black)
box('零点',(0,.002,.003),(.004,.003,.038),orange)
base=empty('小车，来自逐步记录',(0,0,.188))
def cb(n,xyz,dim,mat,b=0):return parent(box(n,xyz,dim,mat,b),base)
def cd(n,x,y,z,r,w,mat):return parent(drum(n,x,y,z,r,w,mat),base)
cb('滑座',(0,.113,-.065),(.186,.22,.051),steel,.009)
cb('滑台',(0,.092,-.033),(.194,.226,.032),teal,.007)
cb('轴座',(0,.000,-.013),(.087,.089,.090),black,.009)
cd('第一被动转轴',0,-.051,0,.032,.095,bright)
for x in (-.067,.067):
    for y in (.035,.172):
        parent(tube('滑台螺钉',(x,y,-.017),(x,y,-.012),.008,black,12),base)
rods=[];L=(.34,.28,.22)
for j,(le,mat) in enumerate(zip(L,(teal,orange,ivory))):
    o=empty('摆杆%d'%(j+1),(0,0,0));rods.append(o)
    thick=(.032,.028,.024)[j]
    # Raised central ribs, rounded ends and two visible fasteners per joint.
    parent(box('连杆骨架',(0,0,le/2),(thick,.017,le),mat,.007),o)
    parent(box('折光脊',(0,-.0087,le*.50),(thick*.25,.001,le*.67),bright,.001),o)
    for zz in (0,le):
        parent(drum('摆杆圆耳',0,0,zz,thick*.62,.018,mat),o)
    parent(drum('轴承外圈',0,-.002,0,thick*.80,.032,black),o)
    parent(drum('轴承压盖',0,-.020,0,thick*.66,.005,bright),o)
    parent(drum('轴端螺塞',0,-.025,0,thick*.34,.005,dark),o)
    parent(drum('内六角',0,-.028,0,thick*.14,.0012,black),o)
parent(drum('顶端配重帽',0,-.003,L[-1],.017,.028,orange),rods[-1])
def pose(t):
    x,*q=state(t);base.location.x=x;angle=0;z=.188
    for j,o in enumerate(rods):
        angle+=q[j]
        o.location=(x,-.090-.019*j,z);o.rotation_euler=(0,angle,0)
        x+=L[j]*math.sin(angle);z+=L[j]*math.cos(angle)
bpy.ops.object.camera_add();cam=bpy.context.object;cam.name='棚拍相机';s.camera=cam
cam.data.type='ORTHO';cam.data.clip_start=.008;cam.data.clip_end=300
def lens(aim,az,elev,span):
    az,elev=map(math.radians,(az,elev));v=Vector((math.sin(az)*math.cos(elev),-math.cos(az)*math.cos(elev),math.sin(elev)))
    cam.location=Vector(aim)+v*6;cam.rotation_euler=(-v).to_track_quat('-Z','Y').to_euler();cam.data.ortho_scale=span
def stage(n):
    h=n/24
    if a.shot=='结构':
        pose(5.8);lens((-.028,.06,.18),32-16*h/4,12-5*h/4,3.54-.18*h/4)
    elif a.shot=='起摆':
        pose(h);lens((-.006,-.03,.158),5,4.6,3.57)
    elif a.shot=='连推':
        pose(6.50+h);lens((.025,-.04,.534),12,5.1,2.05)
    elif a.shot=='末推':
        pose(18.50+h);lens((.105,-.04,.561),-9,4.2,2.02)
    elif a.shot=='关节':
        pose(5.78);lens((-.02,-.00,.20),37,16,.60)
    else:
        pose(2.52);lens((.02,-.03,.00),23,10,2.71)
cnt={'结构':96,'起摆':132,'连推':288,'末推':96,'关节':1,'封面':1}[a.shot]
if a.studio:
    # Ray-traced stills for the title shot and axle close-up. Preview animation
    # uses the same geometry and poses in Workbench, rather than a mesh swap.
    s.render.engine='CYCLES';s.cycles.samples=a.samples
    s.cycles.use_denoising=False;s.cycles.max_bounces=3;s.cycles.transparent_max_bounces=2
    s.view_settings.view_transform='AgX'
    for mat in bpy.data.materials:
        rgb=tuple(mat.diffuse_color);rough=mat.roughness;metal=mat.metallic
        mat.use_nodes=True
        bs=mat.node_tree.nodes.get('Principled BSDF')
        if bs:
            bs.inputs['Base Color'].default_value=rgb
            bs.inputs['Roughness'].default_value=rough
            bs.inputs['Metallic'].default_value=metal
    s.world.use_nodes=True
    bg=s.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value=(.37,.47,.55,1)
    bg.inputs['Strength'].default_value=.48
    def area_light(name,pos,focus,power,tint,w,h):
        lamp=bpy.data.lights.new(name,'AREA');lamp.energy=power;lamp.shape='RECTANGLE'
        lamp.size=w;lamp.size_y=h;lamp.color=tint
        obj=bpy.data.objects.new(name,lamp);s.collection.objects.link(obj)
        obj.location=pos;obj.rotation_euler=(Vector(focus)-obj.location).to_track_quat('-Z','Y').to_euler()
    area_light('上方柔光',(-1.3,-1.5,3.0),(0,0,.20),150,(1,.91,.82),2.1,1.7)
    area_light('右侧条形灯',(1.3,-.28,1.25),(0,0,.15),50,(.69,.89,1),.40,2.0)
    area_light('后缘光',(-.80,1.40,1.65),(0,0,.22),130,(1,.80,.60),1.20,1.6)
a.out.mkdir(parents=True,exist_ok=True)
if a.blend:
    s.frame_start=1;s.frame_end=cnt;s.frame_set(1)
    for i in range(cnt):
        stage(i);fn=i+1
        for obj in (base,*rods,cam):
            obj.keyframe_insert(data_path='location',frame=fn)
            obj.keyframe_insert(data_path='rotation_euler',frame=fn)
        cam.data.keyframe_insert(data_path='ortho_scale',frame=fn)
    for action in bpy.data.actions:
        for fc in action.fcurves:
            for key in fc.keyframe_points:key.interpolation='LINEAR'
    s.frame_set(1)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active;space.region_3d.view_perspective='CAMERA'
                space.overlay.show_overlays=False;space.shading.color_type='MATERIAL'
    bpy.context.preferences.filepaths.save_version=0
    s['轨迹']=str(a.csv.name);s['拍摄段落']=a.shot
    s['说明']='仿真回放，不是实物；转动角按相对坐标累加；杆长单位米。'
    a.blend.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.blend.resolve()),compress=True)
if a.scene_only:
    sys.exit(0)
# One warm Blender session for the whole batch. Numbering starts at zero.
for n in range(a.begin,min(a.end if a.end is not None else cnt,cnt)):
    dest=a.out/('%04d.jpg'%n)
    if dest.is_file() and dest.stat().st_size>1000:continue
    stage(n);s.render.filepath=str(dest.resolve())
    bpy.ops.render.render(write_still=True)
