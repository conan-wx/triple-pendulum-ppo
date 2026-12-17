"""把 Blender 渲染帧、试验曲线和旁白剪成作品短片。"""
import argparse, csv, gzip, math, subprocess
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PAPER=(224,235,241); MUTED=(153,181,191); TEAL=(101,233,207); GOLD=(255,182,92)
BG=(13,23,31)
FPS=24
RUN=[
    (0,4,'末推',0,'','往右推一下。看，三根杆都歪了。'),
    (4,8,'结构',0,'','只靠一辆小车，怎么把它们扶回来？'),
    (8,15,'结构',0,'01 / 机构','这三个转轴都没有电机。能使劲的地方，只有底下这辆小车。'),
    (15,23,'起摆',0,'02 / 起摆','先从自然下垂开始。小车照着算好的路线来回跑，一边跑，一边修正。'),
    (23,30,'起摆',5.0,'03 / 稳摆','到了 4.8 秒，换训练好的策略接手。小车该往哪边推，由它来定。'),
    (30,42,'连推',0,'04 / 外力','现在直接推小车。先向右，再向左；第三下、第四下，每次再加一牛。'),
    (42,49,'末推',0,'05 / 最后一推','最后一下，向右 12 牛。撤力后 1.32 秒，三根杆都回到五度以内。'),
    (49,56,'末推',3.9,'06 / 回到直立','继续往后看。整整一分钟过去，三根杆都没再越过这条线。'),
    (56,59,'结构',1,'','')
]
@lru_cache(None)
def font(n,bold=False):
    p=Path('/usr/share/fonts/opentype/noto')/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')
    return ImageFont.truetype(str(p),n,index=2)
def tx(d,x,y,s,size=26,c=PAPER,bold=False,anc='lt',stroke=0):
    d.text((x,y),s,font=font(size,bold),fill=c,anchor=anc,stroke_width=stroke,stroke_fill=(12,20,27))
def trajectory():
    with gzip.open(ROOT/'试验记录/外力扰动/五次推力逐步记录.csv.gz','rt') as f:
        return list(csv.DictReader(f))
def plot(d,rows,x,y,w,h,mode,elapsed):
    if mode=='all':
        lo,hi,amp=19.,84.,14.
    else:
        lo,hi,amp=18.5,22.45,13.
    def xx(t): return round(x+(t-lo)/(hi-lo)*w)
    def yy(a): return round(y+(amp-a)/2/amp*h)
    d.rounded_rectangle((x-34,y-84,x+w+54,y+h+112),radius=24,fill=(14,29,39,247),outline=(53,86,96,255),width=2)
    d.rectangle((x,yy(5),x+w,yy(-5)),fill=(22,58,59,255))
    if mode=='zoom':
        d.rectangle((xx(19.00),y,xx(19.40),y+h),fill=(73,63,46,255))
    for a in [-10,-5,0,5,10]:
        d.line((x,yy(a),x+w,yy(a)),fill=(65,96,106,255),width=1)
        tx(d,x+7,yy(a)-19,f'{a:+d}°',16,c=MUTED)
    if mode=='all':
        limit=19.+min(1,max(0,elapsed/5.3))*(84.-19.)
        ticks=[20,40,60,84]
    else:
        limit=18.5+min(1,max(0,elapsed/7.))*3.95
        ticks=[19,20,21,22]
    for ti in ticks:
        d.line((xx(ti),y,xx(ti),y+h),fill=(65,96,106,255),width=1)
        tx(d,xx(ti),y+h+14,f'{ti} s',19,c=MUTED,anc='mt')
    for k,col in enumerate((TEAL,GOLD,PAPER),1):
        d.line((x+14+(k-1)*146,y+h+65,x+45+(k-1)*146,y+h+65),fill=col+(255,),width=4)
        tx(d,x+53+(k-1)*146,y+h+54,f'第{k}杆',18,c=MUTED)
        vals=[(xx(ti),yy(float(row[f'rod{k}_tilt_deg']))) for row in rows[max(0,math.ceil(lo*100)):min(len(rows),1+math.floor(limit*100)):2 if mode=='all' else 1] if (ti:=float(row['time_s']))<=hi]
        if len(vals)>1: d.line(vals,fill=col+(255,),width=3)
    if mode=='zoom':
        d.line((xx(limit),y,xx(limit),y+h),fill=(190,210,218,255),width=1)
    if limit>=19.58:
        d.ellipse((xx(19.58)-5,yy(-11.52)-5,xx(19.58)+5,yy(-11.52)+5),fill=GOLD)
    tx(d,x+8,y-58,'三杆偏角 / 相对竖直',24,bold=True)
    if mode=='all' and limit>=20.72:
        d.line((xx(20.72),y,xx(20.72),y+h),fill=TEAL,width=2)

def projection(x,y,z,aim,az,elev,span):
    az,elev=math.radians(az),math.radians(elev)
    x,y,z=(x-aim[0],y-aim[1],z-aim[2])
    right=x*math.cos(az)+y*math.sin(az)
    up=-x*math.sin(az)*math.sin(elev)+y*math.cos(az)*math.sin(elev)+z*math.cos(elev)
    return round(960+1920/span*right),round(540-1920/span*up)

def ring(d,x,y,col,r=13):
    d.ellipse((x-r,y-r,x+r,y+r),outline=(13,26,35,245),width=7)
    d.ellipse((x-r,y-r,x+r,y+r),outline=col,width=3)

@lru_cache(None)
def joint_inset(path):
    with Image.open(path) as im: return im.convert('RGB').resize((413,233),Image.Resampling.LANCZOS)

def make_frame(n,args,rows,subtitles=True):
    t=n/FPS
    a,b,seq,offset,section,caption=next(e for e in RUN if e[0]<=t<e[1])
    u=t-a
    rate=1.
    if a==42: rate=4/7
    elif a==23: rate=0.
    elif a==49: rate=0.
    if a==8: rate=4/7
    elif a==56: rate=.60
    j=max(0,int(round((offset+u*rate)*FPS)))
    caps={'末推':95,'结构':95,'起摆':131,'连推':287}
    j=min(j,caps[seq])
    source=args.frames/seq/f'{j:04d}.jpg'
    hero=args.frames/'棚拍封面'/'0000.jpg'
    if a in (4,56) and hero.is_file():
        with Image.open(hero) as still: img=still.convert('RGB')
        zoom=1+0.028*min(1.,u/4.)
        px=round(1920*(zoom-1)/2); py=round(1080*(zoom-1)/2)
        if px>0 and py>0:
            img=img.crop((px,py,1920-px,1080-py)).resize((1920,1080),Image.Resampling.LANCZOS)
    else:
        with Image.open(source) as f: img=f.convert('RGB')
    if img.size!=(1920,1080): raise ValueError(img.size)
    d=ImageDraw.Draw(img,'RGBA')
    if a in (4,56): 
        d.rectangle((0,0,1920,1080),fill=(8,18,26,57 if a==4 else 161))
        if a==4:
            tx(d,96,152,'运动控制 / 三阶倒立摆',28,TEAL,True,stroke=1)
            tx(d,96,208,'一辆小车，',85,bold=True,stroke=2)
            tx(d,96,310,'怎么立起三根杆？',85,bold=True,stroke=2)
        else:
            tx(d,960,361,'三阶倒立摆',80,bold=True,anc='mt',stroke=2)
            tx(d,960,498,'MuJoCo 仿真轨迹 · Blender 渲染',33,TEAL,anc='mt',stroke=1)
            tx(d,960,569,'台架尚未搭建',29,c=PAPER,anc='mt',stroke=1)
    else:
        d.rounded_rectangle((79,65,440,134),radius=9,fill=(14,31,43,237))
        tx(d,103,85,section or '三阶倒立摆 / 先看最后一推',24,TEAL,True)
        if a==42:
            tx(d,104,159,'0.57 倍慢放',20,PAPER,stroke=1)
        if a==8:
            shot=j/FPS
            row=rows[580]
            px=float(row['x_m']); z=.188; q=0.
            for k,(le,col) in enumerate(zip((.34,.28,.22),(TEAL,GOLD,PAPER)),1):
                y=-.117-.019*(k-1)
                sx,sy=projection(px,y,z,(-.028,.06,.18),32-16*shot/4,12-5*shot/4,3.54-.18*shot/4)
                ring(d,sx,sy,col)
                d.line((sx+14,sy,sx+59,sy),fill=col,width=2)
                d.rounded_rectangle((sx+59,sy-22,sx+275,sy+25),radius=8,fill=(14,31,43,242))
                tx(d,sx+73,sy-13,f'转轴 {k}  /  无电机',19,col,True)
                q+=float(row[f'q{k}_rad'])
                px+=le*math.sin(q); z+=le*math.cos(q)
            inset=args.frames/'棚拍关节'/'0000.jpg'
            if not inset.is_file(): inset=args.frames/'关节'/'0000.jpg'
            if inset.is_file():
                patch=joint_inset(str(inset))
                img.paste(patch,(90,226))
                d.rounded_rectangle((88,224,505,465),radius=8,outline=(112,171,176,255),width=3)
                d.rounded_rectangle((90,468,502,511),radius=8,fill=(14,31,43,237))
                tx(d,109,479,'小车与底部转轴',20,TEAL,True)

        if a in (0,15,30,42):
            sim={0:18.5,15:0.,30:6.5,42:18.5}[a]+j/FPS
            ind=round(sim*100)
            force=float(rows[ind]['external_force_n'])
            d.rounded_rectangle((1460,65,1840,201 if force else 133),radius=9,fill=(14,31,43,233))
            tx(d,1814,86,f'仿真时间  {sim:05.2f} s',24,anc='rt')
            if force:
                if a in (0,30,42):
                    x=float(rows[ind]['x_m'])
                    aim,az,el,sp=((.025,-.04,.534),12,5.1,2.05) if a==30 else ((.105,-.04,.561),-9,4.2,2.02)
                    sx,sy=projection(x,-.095,.145,aim,az,el,sp)
                    # Keep the arrow horizontal: the applied force is in the rail direction.
                    sgn=1 if force>0 else -1
                    xe=sx+sgn*107
                    sy-=62
                    d.line((sx,sy,xe,sy),fill=GOLD,width=8)
                    d.polygon([(xe,sy),(xe-sgn*23,sy-13),(xe-sgn*23,sy+13)],fill=GOLD)
                tx(d,1814,153,f'小车受力  {abs(force):g} N  {"→" if force>0 else "←"}',25,GOLD,True,'rt')
            if a==15 and sim>=3.07:
                d.rounded_rectangle((1430,160,1840,225),radius=9,fill=(14,31,43,232))
                tx(d,1814,181,'3.07 s  首次进入 ±5°',24,TEAL,True,'rt')
            if a==42:
                plot(d,rows,1241,530,560,244,'zoom',u)
                if sim>=19.58:
                    tx(d,1800,467,'下杆最大左偏 11.52°',26,GOLD,True,'rt',stroke=1)

        if a==23:
            d.rounded_rectangle((110,197,585,481),radius=16,fill=(14,31,43,244))
            tx(d,145,235,'摆上去',37,bold=True)
            tx(d,146,291,'轨迹优化 · 时变 LQR',24,TEAL)
            d.line((145,346,545,346),fill=(78,110,117),width=2)
            tx(d,145,375,'接着站住',37,bold=True)
            tx(d,146,430,'4.80 s 切换到 PPO',24,TEAL)
        if a==49:
            d.rectangle((0,155,1920,907),fill=(9,19,27,180))
            plot(d,rows,163,342,1564,376,'all',u)
            tx(d,167,182,'最后一推之后',39,bold=True)
            tx(d,167,246,'横轴放快，原始仿真时间不变',25,MUTED)
            if u>=1.0:
                tx(d,301,287,'撤力 1.32 s 后回到 ±5°',23,TEAL,True)
            if u>=3.5: tx(d,1727,202,'63.28 s',61,TEAL,True,'rt')
    if caption and subtitles:
        # Give subtitles their own strip: no overlay across the hanging rod or rail.
        scaled=img.resize((1813,1020),Image.Resampling.LANCZOS)
        img=Image.new('RGB',(1920,1080),BG); img.paste(scaled,(53,0))
        d=ImageDraw.Draw(img,'RGBA')
        tx(d,960,1029,caption,31,anc='mt')
    return img

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',required=True,type=Path)
    p.add_argument('--audio',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--poster',type=Path)
    p.add_argument('--frame',type=int,help='只生成指定帧的静图')
    args=p.parse_args()
    rows=trajectory()
    if args.frame is not None:
        make_frame(args.frame,args,rows).save(args.output,quality=94)
        return
    if args.poster:
        im=make_frame(6*FPS,args,rows,subtitles=False)
        d=ImageDraw.Draw(im,'RGBA')
        d.rounded_rectangle((99,475,286,539),radius=13,fill=(102,231,208,255))
        tx(d,122,491,'短片  59 秒',28,(10,28,34),True)
        im.save(args.poster,quality=93,optimize=True)
    cmd=['ffmpeg','-y','-hide_banner','-loglevel','warning','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate',str(FPS),'-i','pipe:0']
    if args.audio: cmd+=['-i',str(args.audio),'-c:a','aac','-b:a','112k','-af','apad','-t','59']
    cmd+=['-c:v','libx264','-threads','5','-preset','fast','-crf','20','-maxrate','1600k','-bufsize','3200k','-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for n in range(59*FPS):
            proc.stdin.write(make_frame(n,args,rows).tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('FFmpeg 编码失败')
if __name__=='__main__':
    main()
