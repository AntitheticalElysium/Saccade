"""Learn precise event onset from immediate actor evidence plus the native phase signals."""
from .native import *

class Timing(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(26,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def recent(z):
    # Three causal observations of the closest confident pair, including visibility.
    d=z[...,2]
    ix=(d-((z[...,3]*z[...,5]).clamp_min(.01)).log()).argmin(-1)
    selected=z[torch.arange(len(z)),ix]
    value=torch.stack((selected[:,2]/3,selected[:,3],selected[:,5],selected[:,7]),-1)
    return value[(torch.arange(len(value))[:,None]+torch.arange(-2,1)).clamp_min(0)].flatten(1)


def train_timing():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    folder=OUT/"train"
    packed=torch.load(folder/"event_inputs.pt",weights_only=True)
    data=[dict(np.load(p)) for p in sorted(folder.glob("site*.npz"))]
    p=torch.from_numpy(np.concatenate([np.concatenate([s["factual"][18:20],s["predicted"][:1]]) for s in data]))
    pair,_=features(reader,p,"cpu")
    x=torch.cat([packed["x"][packed["offsets"][:-1]],recent(pair)[2::3]],dim=1)
    y=packed["label"][packed["offsets"][:-1]].float()
    states=[]
    for seed in (212,362,918):
        torch.manual_seed(seed)
        model=Timing()
        opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.05)
        for _ in range(480):
            ix=torch.randint(len(y),(64,))
            loss=nn.functional.binary_cross_entropy_with_logits(model(x[ix]+.03*torch.randn(64,26)),y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        states.append(model.state_dict())
    torch.save(states,OUT/"timing.pt")


def networks():
    result=[]
    for state in torch.load(OUT/"timing.pt",weights_only=True):
        net=Timing()
        net.load_state_dict(state)
        result.append(net.eval())
    return result

if __name__=="__main__":
    train_timing()
