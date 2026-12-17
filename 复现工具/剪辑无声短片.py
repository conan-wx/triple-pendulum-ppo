"""将暗色 Blender 镜头、转轴与仿真轨迹合为一部无声短片。"""
import argparse, csv, gzip, json, math, subprocess
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
W,H,FPS,LEN=1920,1080,24,31
TEAL=(100,246,223); AMBER=(255,174,104); INK=(233,244,246)
FADE=(151,184,200); BASE=(5,12,20); PANEL=(8,20,33,240)
FONT=Path('/usr/share/fonts/opentype/noto')
@lru_cache(None)
def f(sz,bold=False,mono=False):
    if mono:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',sz)
    return ImageFont.truetype(str(FONT/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')),sz,index=2)
def tx(d,x,y,text,sz,color=INK,bold=False,anchor='lt',mono=False):
    d.text((x,y),text,fill=color,font=f(sz,bold,mono),anchor=anchor)
def line(d,a,b,col=TEAL,w=2): d.line((a,b),fill=col,width=w)
def badge(d,xy,s,sz=24,color=TEAL):
    x,y=xy
    w=math.ceil(d.textlength(s,font=f(sz,True)))+34
    d.rounded_rectangle((x,y,x+w,y+sz+23),radius=7,fill=PANEL,outline=color+(160,))
    tx(d,x+17,y+11,s,sz,color,True)
def segment(d,i,section,sub):
    d.rectangle((66,66,70,141),fill=TEAL)
    tx(d,92,65,i,23,TEAL,mono=True)
    tx(d,148,64,section,34,INK,True)
    if sub: tx(d,148,114,sub,21,FADE)
def timebox(d,t,flags='仿真时间'):
    d.rounded_rectangle((1529,63,1853,125),radius=9,fill=PANEL,outline=(60,112,123,255))
    tx(d,1551,83,flags,21,FADE)
    tx(d,1827,82,f'{t:05.2f} s',26,TEAL,anchor='rt',mono=True)
def arrow(d,x,y,force):
    if not force: return
    sign=1 if force>0 else -1
    n=round(abs(force)*11)
    xa=x-sign*47; xb=x-sign*(47+n)
    line(d,(xb,y),(xa,y),AMBER+(58,),22)
    line(d,(xb,y),(xa,y),AMBER,5)
    d.polygon([(xa,y),(xa-sign*19,y-11),(xa-sign*19,y+11)],fill=AMBER)
    tx(d,xb-sign*18,y-12,f'{abs(force):g} N',25,AMBER,True,'rt' if sign>0 else 'lt')
def mix(a,b,t): return a+(b-a)*t
def clamp(t): return min(1,max(0,t))
def ease(t):
    t=clamp(t); return t*t*(3-2*t)
@lru_cache(None)
def read_position(path):
    with gzip.open(path,'rt',encoding='utf-8-sig') as src:
        return [tuple(float(r[k]) for k in ('time_s','x_m','q1_rad','q2_rad','q3_rad','rod1_tilt_deg','rod2_tilt_deg','rod3_tilt_deg','external_force_n')) for r in csv.DictReader(src)]
def pos(rows,t): return rows[min(len(rows)-1,max(0,round(t*100)))]
def screen(proj,p):
    a,az,el,span=proj
    x,y,z=(j-i for j,i in zip(p,a))
    az,el=math.radians(az),math.radians(el)
    return (round(960+1920/span*(x*math.cos(az)+y*math.sin(az))),round(540-1920/span*(-x*math.sin(az)*math.sin(el)+y*math.cos(az)*math.sin(el)+z*math.cos(el))))
@lru_cache(12)
def raw(path):
    with Image.open(path) as im:
        r=im.convert('RGB')
    if r.size!=(1920,1080): raise ValueError((path,r.size))
    return r
def fetch(base,scene,j):
    return raw(str(base/scene/f'{j:04d}.jpg')).copy()
@lru_cache(32)
def frame_data(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}
def data(base,scene,j):
    return frame_data(str(base/scene/f'相机坐标-{j:04d}.json'))
def target(d,p,stop,caption,side=1,color=TEAL):
    x,y=(int(z) for z in p); sx,sy=stop
    if not (70<x<1837 and 50<y<985): return
    d.ellipse((x-16,y-16,x+16,y+16),outline=color+(80,),width=3)
    d.ellipse((x-9,y-9,x+9,y+9),outline=color,width=2)
    d.ellipse((x-2,y-2,x+2,y+2),fill=color)
    line(d,(x+side*15,y),(sx-side*33,sy),color+(180,),2)
    line(d,(sx-side*33,sy),(sx,sy),color,2)
    tx(d,sx+side*12,sy-13,caption,22,color,True,'lt' if side>0 else 'rt')
def plabel(d,x,y,label,color):
    width=d.textlength(label,font=f(25,True))
    d.rounded_rectangle((x-12,y-8,x+width+14,y+34),radius=8,fill=PANEL)
    tx(d,x,y,label,25,color,True)

def front_animation(d,rows,t,exposure=1.):
    # Use the same measured state to draw the technical side projection.
    _,x,q1,q2,q3,*_=pos(rows,t)
    cx,cy=960+x*670,712
    d.line((325,cy+10,1595,cy+10),fill=(33,69,91),width=14)
    for i in range(25):
        xx=325+i*1270/24
        line(d,(xx,cy+23),(xx,cy+(41 if i%6==0 else 33)),(65,107,128),2)
    d.rounded_rectangle((cx-63,cy-22,cx+63,cy+13),radius=7,fill=(26,64,84),outline=TEAL,width=2)
    x0,y0=cx,cy-29
    d.line((x0,179,x0,cy-41),fill=(90,131,153,150),width=2)
    q=0
    for i,(l,j,c) in enumerate(zip((.34,.28,.22),(q1,q2,q3),(TEAL,(110,160,250),INK))):
        q+=j
        x1,y1=x0+670*l*math.sin(q),y0-670*l*math.cos(q)
        line(d,(x0,y0),(x1,y1),c+(50,),26)
        line(d,(x0,y0),(x1,y1),c,6)
        d.ellipse((x0-11,y0-11,x0+11,y0+11),fill=BASE,outline=c,width=3)
        d.ellipse((x0-2,y0-2,x0+2,y0+2),fill=INK)
        x0,y0=x1,y1
def grid(d):
    for xx in range(64,W,64): line(d,(xx,0),(xx,H),(28,58,72,100),1)
    for yy in range(64,H,64): line(d,(0,yy),(W,yy),(28,58,72,100),1)
@lru_cache(None)
def chart_tracks(rows_key,base):
    rows=read_position(rows_key)
    x,y,w,h=base
    points=[]
    for k in (5,6,7):
        points.append([(int(x+(row[0]-19)/65*w),round(y+h/2-row[k]/14*h/2)) for row in rows[1900::4]])
    return points
def chart(d,t,path):
    x,y,w,h=172,400,1576,447
    d.rounded_rectangle((114,321,1806,918),radius=20,fill=(6,17,30,245),outline=(46,94,116,245),width=2)
    yy=lambda a:round(y+h/2-a/14*h/2)
    xx=lambda val:round(x+(val-19)/65*w)
    d.rectangle((x,yy(5),x+w,yy(-5)),fill=(16,67,65,218))
    for a in (10,5,0,-5,-10):
        line(d,(x,yy(a)),(x+w,yy(a)),(54,97,113,210),1)
        tx(d,x+9,yy(a)-22,f'{a:+d}°',17,FADE)
    for ti in (20,40,60,84):
        line(d,(xx(ti),y),(xx(ti),y+h),(47,87,105,224),1)
        tx(d,xx(ti),y+h+16,f'{ti} s',20,FADE,anchor='mt',mono=True)
    k=ease(t/3.25)
    for i,(p,c) in enumerate(zip(chart_tracks(path,(x,y,w,h)),(TEAL,AMBER,(229,233,242)))):
        line(d,(1370+i*125,357),(1403+i*125,357),c,3)
        tx(d,1414+i*125,347,f'第{i+1}杆',18,c)
        d.line(p[:max(2,round(k*len(p)))],fill=c,width=3)
    tx(d,132,198,'三根杆回到竖直',44,INK,True)
    tx(d,136,272,'撤力 1.32 s 后回到 ±5°',24,TEAL)
    if k>.08: line(d,(xx(20.72),y),(xx(20.72),y+h),TEAL+(165,),2)
    if t>1.3:
        tx(d,1750,188,'63.28 s',80,TEAL,True,'rt',True)
        tx(d,1742,281,'连续留在 ±5° 内',23,FADE,False,'rt')
    tx(d,132,353,'倾角 / 相对于竖直方向',20,FADE)
    tx(d,1770,969,'MuJoCo 仿真 · Blender 渲染',24,FADE,anchor='rt')
def master(n,base,rows,path):
    t=n/FPS
    if t<2.625:
        ts=18.85+t*.61
        j=max(0,min(round((ts-18.85)*24),51))
        im=fetch(base,'受推',j); d=ImageDraw.Draw(im,'RGBA')
        segment(d,'01','向右推一下','12 N   /   0.40 s')
        timebox(d,ts)
        q=pos(rows,ts)
        m=data(base,'受推',j)
        if q[-1] and '力尾' in m:
            xx,yy=map(round,m['力尾']); plabel(d,xx-73,yy-67,'向右 12 N',AMBER)
        if ts>=19.40:
            badge(d,(121,882),('撤力后，第 1 杆还在向左偏' if ts<19.58 else '撤力后的最大左偏 · 19.58 s'),30,AMBER)
        if ts>=19.58:
            tx(d,119,760,'11.52°',86,AMBER,True,mono=True)
    elif t<7:
        u=(t-2.625)/4.375
        j=min(47,round(47*u)); im=fetch(base,'拆解',j); d=ImageDraw.Draw(im,'RGBA')
        m=data(base,'拆解',j)
        segment(d,'02','三处转轴','机构拆解示意 · 三个关节无电机')
        tx(d,103,791,'只驱动小车',60,INK,True)
        line(d,(108,877),(367,877),AMBER,3)
        tx(d,109,904,'沿导轨左右运动',26,FADE)
        for i,(key,txt) in enumerate((('三轴','03  上转轴'),('二轴','02  中转轴'),('根转轴','01  下转轴'))):
            if u>.14+.12*i and key in m:
                target(d,m[key],(1370,211+185*i),txt)
        if '小车' in m and u>.42:
            target(d,m['小车'],(702,775),'水平驱动力',-1,AMBER)

    elif t<14:
        u=t-7.; ts=min(5.45,u/7*5.5)
        # The close push-in covers the highest-motion one-second window.
        if 2.132<=ts<=3.07:
            j=round((ts-2.12)*48); im=fetch(base,'起摆',max(0,min(j,47)))
        else:
            j=round(ts*24); im=fetch(base,'全程',max(0,min(j,131)))
        d=ImageDraw.Draw(im,'RGBA'); segment(d,'03','从自然下垂起摆','先算起摆路线，运动中纠偏'); timebox(d,ts)
        d.rounded_rectangle((106,916,1814,988),radius=10,fill=PANEL)
        x0,x1=135,1780; y=951
        line(d,(x0,y),(x1,y),(42,73,92),3)
        xq=round(mix(x0,x1,clamp(ts/5.5)))
        xc=round(mix(x0,x1,4.8/5.5))
        line(d,(x0,y),(min(xc,xq),y),AMBER,4)
        if xq>xc: line(d,(xc,y),(xq,y),TEAL,4)
        d.ellipse((xq-6,y-6,xq+6,y+6),fill=INK)
        if ts>=4.80:
            badge(d,(1232,746),'4.80 s · PPO 接手',31,TEAL)
            tx(d,1246,817,'位置、角度和速度  →  水平推力',22,FADE)

    elif t<21:
        k=min(3,int((t-14)/1.75)); u=(t-14)-k*1.75
        ts=(6.83,9.83,12.83,15.83)[k]+u*.83
        j=k*41+min(40,max(0,round((ts-(6.78,9.78,12.78,15.78)[k])*24)))
        exists=(base/'四推'/f'{j:04d}.jpg').is_file()
        if exists:
            im=fetch(base,'四推',j); d=ImageDraw.Draw(im,'RGBA')
            ts=(6.78,9.78,12.78,15.78)[k]+(j%41)/24
        else:
            im=Image.new('RGB',(W,H),BASE);d=ImageDraw.Draw(im,'RGBA');grid(d)
            front_animation(d,rows,ts)
            r=pos(rows,ts)
            if r[-1]: arrow(d,round(960+r[1]*670),659,r[-1])
        segment(d,'04','外力加在小车上','前四次 · 同一段仿真轨迹'); timebox(d,ts)
        d.rounded_rectangle((104,844,1816,982),radius=13,fill=(5,16,28,219))

        for j,fval in enumerate((8,-9,10,-11)):
            tx(d,179+j*470,880,f'{fval:+d} N',54,AMBER if j==k else FADE,True,mono=True)
            line(d,(182+j*470,954),(292+j*470,954),AMBER if j==k else (37,77,96),4)
    elif t<26.8:
        u=(t-21);ts=18.85+u*.35
        j=max(0,min(round((ts-18.85)*24),51));im=fetch(base,'受推',j);d=ImageDraw.Draw(im,'RGBA')
        m=data(base,'受推',j)
        segment(d,'05','第五推','按 0.35 倍放慢'); timebox(d,ts)
        q=pos(rows,ts)
        if q[-1] and '力尾' in m:
            xx,yy=map(round,m['力尾']); plabel(d,xx-73,yy-67,'向右 12 N',AMBER)
        if 19.40<=ts<20.72: badge(d,(105,882),'外力已经撤去',28,AMBER)
        if ts>=19.58:
            tx(d,130,222,'第 1 杆最大左偏',24,FADE,True)
            tx(d,130,274,'11.52°',87,AMBER,True,mono=True)
            if '二轴' in m:
                target(d,m['二轴'],(553,468),'第 1 杆上端',-1,AMBER)
            # Angle graphic is schematic and linked to the measured peak.
            xx,yy=320,674
            line(d,(xx,yy),(xx,yy-224),FADE,3)
            angle=math.radians(11.52)
            line(d,(xx,yy),(xx-224*math.sin(angle),yy-224*math.cos(angle)),AMBER,5)
            d.arc((xx-134,yy-134,xx+134,yy+134),258.48,270,fill=AMBER,width=3)
        if ts>=20.72:
            badge(d,(1190,867),'撤力 1.32 s · 三杆回到 ±5°',30)
    else:
        im=Image.new('RGB',(W,H),BASE);d=ImageDraw.Draw(im,'RGBA');grid(d)
        segment(d,'06','稳下来','第五推以后的完整记录')
        chart(d,t-26.8,path)
    # Consistent short chapter progress rather than a block of subtitles.
    d.line(((92,1038),(1828,1038)),fill=(37,65,82,235),width=2)
    d.line(((92,1038),(92+int(1736*t/LEN),1038)),fill=TEAL,width=3)
    return im
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--frame',type=int)
    p.add_argument('--poster',type=Path)
    a=p.parse_args()
    path=str(ROOT/'试验记录/外力扰动/五次推力逐步记录.csv.gz')
    rows=read_position(path)
    if a.poster:
        im=fetch(a.frames,'封面',0); d=ImageDraw.Draw(im,'RGBA')
        tx(d,101,161,'三阶倒立摆 / 作品短片',29,TEAL,True)
        tx(d,97,228,'只推小车',88,INK,True)
        tx(d,99,338,'怎么立住三根杆？',65,INK,True)
        line(d,(105,450),(395,450),TEAL,3)
        tx(d,108,493,'31 秒 · 无声',29,FADE)
        im.save(a.poster,quality=94,optimize=True)
    if a.frame is not None:
        master(a.frame,a.frames,rows,path).save(a.output,quality=94); return
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','5','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(a.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for n in range(FPS*LEN):
            proc.stdin.write(master(n,a.frames,rows,path).tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('FFmpeg 编码失败')
if __name__=='__main__':
    main()
