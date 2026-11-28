import pcbnew,sys
L='/usr/share/kicad/footprints/'
for a in sys.argv[1:]:
    lib,n=a.split(':')
    f=pcbnew.FootprintLoad(L+lib+'.pretty',n)
    bb=f.GetBoundingBox(False,False)
    print(n,'bbox',round(pcbnew.ToMM(bb.GetLeft()),2),round(pcbnew.ToMM(bb.GetTop()),2),round(pcbnew.ToMM(bb.GetRight()),2),round(pcbnew.ToMM(bb.GetBottom()),2))
    print('  ',' '.join('%s@%.2f,%.2f%s'%(p.GetNumber(),pcbnew.ToMM(p.GetPosition().x),pcbnew.ToMM(p.GetPosition().y),'T' if p.GetAttribute()==pcbnew.PAD_ATTRIB_PTH else '') for p in f.Pads()))
