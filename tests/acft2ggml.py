"""acft2ggml.py STOCK_GGML SAFETENSORS OUT: puts fine-tuned HF Whisper weights into a stock ggml file of the same shape."""
import json,struct,sys
import numpy as np
g=bytearray(open(sys.argv[1],'rb').read()); raw=open(sys.argv[2],'rb').read()
hl=struct.unpack('<Q',raw[:8])[0]; hdr=json.loads(raw[8:8+hl]); base=8+hl
def hf(name):
    side,rest=name.split('.',1); p=f'model.{side}.'
    fixed={'positional_embedding':'embed_positions.weight','token_embedding.weight':'embed_tokens.weight','ln_post.weight':'layer_norm.weight','ln_post.bias':'layer_norm.bias','ln.weight':'layer_norm.weight','ln.bias':'layer_norm.bias'}
    if rest in fixed: return p+fixed[rest]
    if not rest.startswith('blocks.'): return p+rest
    _,i,r=rest.split('.',2)
    for a,b in [('cross_attn_ln.','encoder_attn_layer_norm.'),('attn_ln.','self_attn_layer_norm.'),('mlp_ln.','final_layer_norm.'),('mlp.0.','fc1.'),('mlp.2.','fc2.'),('cross_attn.query.','encoder_attn.q_proj.'),('cross_attn.key.','encoder_attn.k_proj.'),('cross_attn.value.','encoder_attn.v_proj.'),('cross_attn.out.','encoder_attn.out_proj.'),('attn.query.','self_attn.q_proj.'),('attn.key.','self_attn.k_proj.'),('attn.value.','self_attn.v_proj.'),('attn.out.','self_attn.out_proj.')]:
        if r.startswith(a): return f'{p}layers.{i}.{b}{r[len(a):]}'
    raise SystemExit('no name for '+name)
pos=48; m,f=struct.unpack_from('<2i',g,pos); pos+=8+m*f*4; n,=struct.unpack_from('<i',g,pos); pos+=4
for _ in range(n): l,=struct.unpack_from('<I',g,pos); pos+=4+l
k=0
while pos<len(g):
    nd,nl,ty=struct.unpack_from('<3i',g,pos); pos+=12; d=struct.unpack_from(f'<{nd}i',g,pos); pos+=4*nd; name=g[pos:pos+nl].decode(); pos+=nl
    c=int(np.prod(d)); size=c*(2 if ty else 4); t=hdr[hf(name)]; assert t['dtype']=='F32' and int(np.prod(t['shape']))==c,(name,t,d)
    a=np.frombuffer(raw,'<f4',c,base+t['data_offsets'][0]); g[pos:pos+size]=(a.astype('<f2') if ty else a).tobytes(); pos+=size; k+=1
open(sys.argv[3],'wb').write(g); print(k,'tensors written to',sys.argv[3])
