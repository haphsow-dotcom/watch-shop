import io,os,time,urllib.request,numpy as np,cv2
from PIL import Image,ImageFilter,ImageEnhance
from rembg import remove,new_session
U='https://upload.wikimedia.org/wikipedia/commons/'
# id: (url path, (W,H) of image, crop box in 1040x992 viewer screenshot, model)
L={
'rolex-gmt':('thumb/9/91/Rolex_GMT-Master_II_ref._126713GRNR.jpg/960px-Rolex_GMT-Master_II_ref._126713GRNR.jpg',(960,1280),(300,140,760,790),'i'),
'rolex-daytona':('thumb/2/28/Rolex_Le_Mans_Daytona_126528LN.jpg/960px-Rolex_Le_Mans_Daytona_126528LN.jpg',(960,1440),(190,320,850,640),'i'),
'rolex-op34':('a/a8/Rolex_Oyster_Perpetual_34_ref._124200_con_bracciale_Oyster_e_lunetta_liscia.jpg',(840,1298),(200,0,840,992),'i'),
'rolex-lady':("thumb/7/78/Lady%27s_Rolex_%2840213604532%29.jpg/960px-Lady%27s_Rolex_%2840213604532%29.jpg",(960,1440),(340,120,720,830),'i'),
'rolex-airking':('thumb/c/c6/Rolex_Air-King_ref._126900%2C_risalente_al_2022.jpg/960px-Rolex_Air-King_ref._126900%2C_risalente_al_2022.jpg',(960,1326),(280,120,810,992),'i'),
'cartier-tankmust':('thumb/f/fc/Cartier_Tank_Must%2C_2021.jpg/960px-Cartier_Tank_Must%2C_2021.jpg',(960,1032),(160,0,620,620),'u'),
'cartier-tanklouis':('d/d4/Cartier_Tank_Louis_Cartier_in_oro%2C_ref._96065.jpg',(360,360),(340,316,700,676),'i'),
'cartier-ruban':('thumb/4/49/Cartier_Panth%C3%A8re_Ruban.jpg/960px-Cartier_Panth%C3%A8re_Ruban.jpg',(960,960),(120,130,920,910),'i'),
'cartier-trianon':('thumb/3/37/Cartier_Santos_Trianon.jpg/960px-Cartier_Santos_Trianon.jpg',(960,960),(40,20,1000,960),'i'),
'cartier-panthere':('thumb/1/19/Cartier_Panthere_lady%27s_2_tone_watch.jpg/960px-Cartier_Panthere_lady%27s_2_tone_watch.jpg',(960,640),(150,230,860,770),'i'),
'tissot-quickster':('thumb/1/19/Tissot_chronograph_watch_on_white_background.jpg/960px-Tissot_chronograph_watch_on_white_background.jpg',(960,999),(100,0,940,992),'i'),
'tissot-seastar':('thumb/2/23/Tissot_watch_Seastar_collection_23_January_2025_Philippines_green4.jpg/960px-Tissot_watch_Seastar_collection_23_January_2025_Philippines_green4.jpg',(960,1149),(260,10,900,900),'u'),
'tissot-prx':('thumb/c/cc/Tissot_watch_PRX_collection_23_January_2025_Philippines_black2.jpg/960px-Tissot_watch_PRX_collection_23_January_2025_Philippines_black2.jpg',(960,1502),(240,130,760,900),'i'),
'tissot-couturier':('thumb/4/43/Tissot_Couturier_watch_on_hand.jpg/960px-Tissot_Couturier_watch_on_hand.jpg',(960,720),(270,180,780,830),'i'),
'tissot-lady':('thumb/8/82/Tissot_dress_watch_da_donna%2C_met%C3%A0_anni_%2760_circa.jpg/960px-Tissot_dress_watch_da_donna%2C_met%C3%A0_anni_%2760_circa.jpg',(960,1092),(230,0,800,992),'u'),
'patek-calatrava':('thumb/5/56/Patek_Philippe_Calatrava%2C_dress_watch_per_eccellenza.jpg/960px-Patek_Philippe_Calatrava%2C_dress_watch_per_eccellenza.jpg',(960,1341),(240,0,720,992),'i'),
'patek-lady':('thumb/5/53/Women%27s_wristwatch_by_Patek_Philippe_SA_-_around_1960_-_watch_and_bracelet_in_.750_yellow_gold.jpg/960px-Women%27s_wristwatch_by_Patek_Philippe_SA_-_around_1960_-_watch_and_bracelet_in_.750_yellow_gold.jpg',(960,705),(56,165,333,441),'i'),
'ap-offshore':('thumb/7/7c/Royal_Oak_Offshore_watch_by_Audemars_Piguet.JPG/960px-Royal_Oak_Offshore_watch_by_Audemars_Piguet.JPG',(960,637),(280,178,840,800),'i'),
'omega-seamaster':('thumb/e/ed/Omega_Seamaster_Professional_Chronometer.jpg/960px-Omega_Seamaster_Professional_Chronometer.jpg',(960,1496),(260,0,780,992),'i'),
'omega-speedmaster':('thumb/4/4b/Omega_Speedmaster_Automatic_%28reduced%29.jpg/960px-Omega_Speedmaster_Automatic_%28reduced%29.jpg',(960,644),(370,330,680,818),'u'),
}
WB={'ap-offshore':.8,'rolex-airking':.6,'tissot-seastar':.6,'rolex-op34':.4,'rolex-gmt':.3,'tissot-quickster':.5,'tissot-couturier':.4,'omega-seamaster':.3,'tissot-prx':.5}
W,H=800,1000
y,x=np.mgrid[0:H,0:W].astype(np.float32)
d=np.sqrt(((x-W/2)/W)**2+((y-H*0.42)/H)**2);t=np.clip(d/0.75,0,1)[...,None]
BG=(np.array([58,61,66])*(1-t)+np.array([18,19,22])*t).astype(np.uint8)
S={'i':new_session('isnet-general-use'),'u':new_session('u2net')}
def clean(a):
    a=a.copy();a[a<40]=0
    n,lab,st,_=cv2.connectedComponentsWithStats((a>0).astype(np.uint8),8)
    if n>1:
        big=1+np.argmax(st[1:,cv2.CC_STAT_AREA]);keep=np.zeros_like(a,bool)
        for i in range(1,n):
            if st[i,cv2.CC_STAT_AREA]>=0.06*st[big,cv2.CC_STAT_AREA]:keep|=lab==i
        a[~keep]=0
    return cv2.GaussianBlur(a,(3,3),0)
for k,(p,(iw,ih),(x0,y0,x1,y1),m) in L.items():
    for tr in range(6):
        try:
            req=urllib.request.Request(U+p,headers={'User-Agent':'watch-shop-site-build/1.0 (GitHub Actions)'})
            data=urllib.request.urlopen(req,timeout=60).read();break
        except Exception as e:
            print('retry',k,e);time.sleep(15*(tr+1))
    time.sleep(3)
    im=Image.open(io.BytesIO(data)).convert('RGB')
    assert im.size==(iw,ih),(k,im.size)
    s=min(1,1040/iw,992/ih);ox=(1040-iw*s)/2;oy=(992-ih*s)/2
    box=tuple(int(round(v)) for v in (max(0,(x0-ox)/s),max(0,(y0-oy)/s),min(iw,(x1-ox)/s),min(ih,(y1-oy)/s)))
    src=im.crop(box)
    cut=np.array(remove(src,session=S[m]).convert('RGBA'))
    a=clean(cut[...,3]);rgb=cut[...,:3]
    ys,xs=np.where(a>0);rgb=rgb[ys.min():ys.max()+1,xs.min():xs.max()+1];a=a[ys.min():ys.max()+1,xs.min():xs.max()+1]
    h,w=a.shape;sc=min(W*0.78/w,H*0.8/h);nw,nh=int(w*sc),int(h*sc)
    rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LANCZOS4);a=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_LINEAR)
    if k in WB:
        mm=a>128;mean=rgb[mm].reshape(-1,3).mean(0);g=mean.mean();rgb=np.clip(rgb*(g/mean)**WB[k],0,255).astype(np.uint8)
    if k=='omega-seamaster':
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);hh,ss=hsv[...,0],hsv[...,1]
        yy,xx=np.mgrid[0:nh,0:nw];far=np.hypot(xx-nw/2,yy-nh*0.5)>nw*0.36
        red=((hh<12)|(hh>165))&(ss>60)&far;hsv[...,1][red]=(ss[red]*0.08).astype(np.uint8);rgb=cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    q=Image.fromarray(rgb).filter(ImageFilter.UnsharpMask(radius=2,percent=110 if sc>1.3 else 70,threshold=2))
    rgb=np.array(ImageEnhance.Color(ImageEnhance.Contrast(q).enhance(1.08)).enhance(1.05))
    out=BG.astype(np.float32).copy();ox2,oy2=(W-nw)//2,int((H-nh)*0.42)
    sh=np.zeros((H,W),np.float32);sh[oy2+18:oy2+18+nh,ox2:ox2+nw]=a/255.
    out*=(1-cv2.GaussianBlur(sh,(0,0),26)*0.75)[...,None]
    af=(a/255.)[...,None];out[oy2:oy2+nh,ox2:ox2+nw]=out[oy2:oy2+nh,ox2:ox2+nw]*(1-af)+rgb*af
    Image.fromarray(np.clip(out,0,255).astype(np.uint8)).resize((640,800),Image.LANCZOS).save(k+'.webp','WEBP',quality=78,method=6)
    print('ok',k,box)
