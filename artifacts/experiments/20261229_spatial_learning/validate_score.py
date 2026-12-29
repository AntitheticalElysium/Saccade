"""Check the independent visibility panel and relative coordinates before any DEV inference."""
from pathlib import Path
import numpy as np
import physical29 as J
from score29 import fixed,write

class Reading(dict):
    @property
    def files(self):
        return list(self.keys())

def run():
    seen,count,rays,hit,items,unique=0,0,0,0,0,0
    plan=fixed()
    for (g,j),(t,labels) in plan.items():
        seen+=len(t)
        count+=(labels==4).sum()
        pose=J.raw(g)[0][j]
        mock=Reading(pose=pose,field_full=np.zeros((1001,2,24)))
        addr=J.address(g,j,mock)
        assert np.array_equal(addr["full"],addr["exact"])
        assert np.array_equal(addr["full"],addr["file"])
        rays+=int(addr["full"][0]);hit+=int(addr["full"][1])
        r=J.relation(g,j,mock,np.zeros((1001,2),int))
        items+=int(r["all"]["file"][0]);unique+=int(r["distinct"]["file"][0])
        assert int(r["all"]["full_ray_later"][1])==0
        assert np.allclose(r["all"]["full_later"],r["all"]["file"])
        m,who,_,_,cut,_,_,pixels,_=J.items(g,j)
        for u,v,start in zip(m,who,cut):
            assert not pixels[start:u+1,v].any()
    result=dict(questions=seen,returns=int(count),eligible=rays,ceiling=hit,hidden=items,distinct=unique)
    print(result)
    assert count==6928 and rays==9944 and hit==9939 and items==9397
    write("judge_check",result)

if __name__=="__main__":run()
