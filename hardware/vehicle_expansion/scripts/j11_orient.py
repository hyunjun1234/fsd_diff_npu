# Solves ERM8 plug placement on VEB B.Cu so each plug pad N lies exactly over baseboard ERF8 pad N.
import pcbnew, os
lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kicad', 'VEB.pretty')
def sock(n):
    k=(n-1)//2; lx=-15.599+0.8*k; ly=2.249 if n%2 else -2.249
    return (143.75-ly, 98.75+lx)          # ERF8 at rot -90 on baseboard top
res=[]
for rot in (0,90,180,270):
    b=pcbnew.BOARD(); f=pcbnew.FootprintLoad(lib,'Samtec_ERM8-040-DV_Plug_Bottom'); b.Add(f)
    f.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(143.75),pcbnew.FromMM(98.75)))
    f.Flip(f.GetPosition(), False); f.SetOrientationDegrees(rot)
    err=max(max(abs(pcbnew.ToMM(p.GetPosition().x)-sock(int(p.GetNumber()))[0]),abs(pcbnew.ToMM(p.GetPosition().y)-sock(int(p.GetNumber()))[1])) for p in f.Pads() if p.GetNumber())
    holes=sorted((round(pcbnew.ToMM(p.GetPosition().x),3),round(pcbnew.ToMM(p.GetPosition().y),3)) for p in f.Pads() if not p.GetNumber())
    res.append((round(err,4),rot,holes))
    p1=[p for p in f.Pads() if p.GetNumber()=='1'][0]
    print('rot',rot,'flipped(B.Cu) maxerr',round(err,4),'pin1',round(pcbnew.ToMM(p1.GetPosition().x),3),round(pcbnew.ToMM(p1.GetPosition().y),3),'npth',holes)
print('socket pin1',sock(1),'socket NPTH',(145.249,81.35),(145.249,116.149))
