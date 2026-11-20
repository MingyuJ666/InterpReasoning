# equivalence check: adapted extraction vs original full computation on a short text
import sys,torch,numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
M=sys.argv[1]; layers=[int(x) for x in sys.argv[2].split(',')]
tok=AutoTokenizer.from_pretrained(M); model=AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,device_map="cuda").eval()
ids=tok("Solve 3+4. Step 1: 3+4=7. The final answer is 7. "*200,return_tensors="pt",add_special_tokens=False)["input_ids"].cuda()
with torch.no_grad():
    o=model(ids,output_hidden_states=True); H=[o.hidden_states[l][0].float() for l in layers]
    lp=torch.log_softmax(o.logits[0].float(),-1); nll=-lp[:-1].gather(-1,ids[0,1:,None])[:,0]; ent=-(lp[:-1].exp()*lp[:-1]).sum(-1)
    del o,lp
    base=model.model; dec=base.layers if hasattr(base,"layers") else base.language_model.layers
    norm=base.norm if hasattr(base,"norm") else base.language_model.norm; emb=base.embed_tokens if hasattr(base,"embed_tokens") else base.language_model.embed_tokens
    keep={}; n=len(dec)
    for l in layers: (emb if l==0 else norm if l==n else dec[l-1]).register_forward_hook(lambda m,a,out,l=l: keep.__setitem__(l,(out[0] if isinstance(out,tuple) else out)[0]))
    out=base(ids,use_cache=False); h=out.last_hidden_state[0]
    nll2=torch.zeros(ids.shape[1],device="cuda"); ent2=torch.zeros_like(nll2)
    for s in range(0,ids.shape[1]-1,1024):
        e=min(s+1024,ids.shape[1]-1); q=torch.log_softmax(model.lm_head(h[s:e]).float(),-1)
        nll2[s+1:e+1]=-q.gather(-1,ids[0,s+1:e+1,None])[:,0]; ent2[s+1:e+1]=-(q.exp()*q).sum(-1)
print("T",ids.shape[1],"hidden maxdiff",max(float((keep[l].float()-H[i]).abs().max()) for i,l in enumerate(layers)),"nll maxdiff",float((nll2[1:]-nll).abs().max()),"ent maxdiff",float((ent2[1:]-ent).abs().max()))
