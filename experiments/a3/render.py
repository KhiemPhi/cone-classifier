"""Phase A3 renderer: grey objects of four families on a ground plane, ray-marched on the GPU under directional lights.

Every image is rendered from its own pose, light directions and intensities; lights are summed as linear radiance inside one render
(direct light with cast shadows, Lambert + Phong, plus a small ambient term). No image is a sum of other images.
Object i has two look-alikes (variant 1 and 2) with the same family, albedo and base orientation and a changed shape."""
import math

import numpy as np
import torch
import torch.nn.functional as F

DEV = 'cuda'; FAMILIES = ('sphere', 'pyramid', 'cylinder', 'torus'); SIZE = 224; AA = 2; GROUND = -.72
POOL = dict(dev=3001, eval=9001)   # disjoint object generators; 'eval' is rendered only after PROTOCOL.md is frozen


def make_object(pool, i, twin=0, change=1.):
    """Shape and albedo parameters of object i (family i mod 4). Variants 1 and 2 add a shape change of relative size `change`."""
    g = np.random.default_rng([POOL[pool], i]); p = dict(family=i % 4, stretch=g.uniform(.78, 1.22, 3), twist=g.uniform(-.7, .7), taper=g.uniform(-.25, .25), bump=g.uniform(.0, .035),
        bfreq=g.uniform(4, 9, 3)*g.choice([-1, 1], 3), bphase=g.uniform(0, 2*np.pi, 3), yaw=g.uniform(0, 2*np.pi), tilt=g.uniform(-.35, .35, 2),
        afreq=g.normal(size=(4, 3))*2.6, aphase=g.uniform(0, 2*np.pi, 4), amean=g.uniform(.4, .7), aamp=g.uniform(.08, .22))
    if twin:
        h = np.random.default_rng([POOL[pool], i, int(twin)]); p['stretch'] = np.clip(p['stretch']*np.exp(h.choice([-1, 1], 3)*h.uniform(.08, .16, 3)*change), .65, 1.4)
        p['twist'] += h.choice([-1, 1])*h.uniform(.25, .5)*change; p['taper'] = np.clip(p['taper']+h.choice([-1, 1])*h.uniform(.1, .2)*change, -.4, .4)
    return p


def stack(objs, key): return torch.as_tensor(np.stack([np.asarray(o[key], dtype=np.float32) for o in objs]), device=DEV, dtype=torch.float32)


def rot(yaw, tx, ty):
    c, s = torch.cos, torch.sin; o = torch.zeros_like(yaw); e = torch.ones_like(yaw); m = lambda *r: torch.stack(r, -1).reshape(-1, 3, 3)
    return m(c(yaw), -s(yaw), o, s(yaw), c(yaw), o, o, o, e)@m(e, o, o, o, c(tx), -s(tx), o, s(tx), c(tx))@m(c(ty), o, s(ty), o, e, o, -s(ty), o, c(ty))


class Scene:
    """A batch of objects with per-image pose. Points are B x N x 3."""
    def __init__(self, objs, dyaw, shift):
        S = lambda k: stack(objs, k); self.fam = torch.as_tensor([o['family'] for o in objs], device=DEV); tilt = S('tilt'); self.Rm = rot(S('yaw')+dyaw, tilt[:, 0], tilt[:, 1])
        self.s, self.tw, self.tp, self.b, self.bf, self.bp = S('stretch'), S('twist'), S('taper'), S('bump'), S('bfreq'), S('bphase'); self.af, self.ap, self.am, self.aa = S('afreq'), S('aphase'), S('amean'), S('aamp'); self.shift = shift

    def local(self, p): return (p-self.shift[:, None])@self.Rm      # R^T p for row vectors

    def sdf(self, p):
        q = self.local(p)/self.s[:, None]; x, y, z = q.unbind(-1); k = 1+self.tp[:, None]*z; a = self.tw[:, None]*z; c, s = torch.cos(a), torch.sin(a); x, y = (c*x-s*y)/k, (s*x+c*y)/k
        r = (x*x+y*y+1e-12).sqrt(); out = torch.empty_like(x); f = self.fam
        for j in range(4):
            m = f == j
            if not m.any(): continue
            X, Y, Z, Q = x[m], y[m], z[m], r[m]
            if j == 0: d = (Q*Q+Z*Z).sqrt()-.6
            elif j == 1: d = torch.maximum((torch.maximum(X.abs(), Y.abs())*1.15+(Z-.62)*.62)/1.307, -.5-Z)
            elif j == 2: d = torch.maximum(Q-.46, Z.abs()-.52)
            else: d = ((Q-.46)**2+Z*Z+1e-12).sqrt()-.2
            out[m] = d
        B = (torch.sin(self.bf[:, None, 0]*x+self.bp[:, None, 0])+torch.sin(self.bf[:, None, 1]*y+self.bp[:, None, 1])+torch.sin(self.bf[:, None, 2]*z+self.bp[:, None, 2]))/3
        return (out+self.b[:, None]*B)*.6      # .6: Lipschitz safety factor for stretch, twist, taper and bumps

    def albedo(self, p): q = self.local(p); return (self.am[:, None]+self.aa[:, None]*torch.sin(q@self.af.transpose(1, 2)+self.ap[:, None]).sum(-1)/1.5).clamp(.06, .95)

    def normal(self, p, e=2e-3):
        k = torch.tensor([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1.]], device=DEV); return F.normalize(sum(v*self.sdf(p+e*v)[..., None] for v in k), dim=-1)


def direction(az, el): return torch.stack([torch.cos(el)*torch.cos(az), torch.cos(el)*torch.sin(az), torch.sin(el)], -1)


@torch.no_grad()
def render(objs, dyaw, shift, cam_az, cam_el, light_az, light_el, power, ambient=.06, size=SIZE, aa=AA, steps=90, shadow=45):
    """Linear radiance, B x size x size. light_az, light_el, power: B x L tensors (power 0 = lamp off). Angles in radians."""
    B = len(objs); n = size*aa; sc = Scene(objs, dyaw, shift); o = direction(cam_az, cam_el)*4.2; tgt = torch.tensor([0, 0, -.12], device=DEV); fw = F.normalize(tgt-o, dim=-1)
    rt = F.normalize(torch.linalg.cross(fw, torch.tensor([0, 0, 1.], device=DEV).expand_as(fw)), dim=-1); up = torch.linalg.cross(rt, fw); u = (torch.arange(n, device=DEV)+.5)/n*2-1; v, w = torch.meshgrid(-u, u, indexing='ij'); h = math.tan(math.radians(13.5))
    d = F.normalize(fw[:, None]+h*(w.reshape(1, -1, 1)*rt[:, None]+v.reshape(1, -1, 1)*up[:, None]), dim=-1); O = o[:, None]; t = torch.full(d.shape[:2], 2.6, device=DEV)
    for _ in range(steps): t = (t+sc.sdf(O+t[..., None]*d)).clamp(max=9)
    P = O+t[..., None]*d; hit = (sc.sdf(P).abs() < 4e-3) & (t < 8); tg = (GROUND-O[..., 2])/d[..., 2]; hit &= t < tg; P = torch.where(hit[..., None], P, O+tg[..., None]*d)
    N = torch.where(hit[..., None], sc.normal(P), torch.tensor([0, 0, 1.], device=DEV)); al = torch.where(hit, sc.albedo(P), torch.full_like(t, .45)); img = ambient*al
    for l in range(power.shape[1]):
        pw = power[:, l, None]
        if not (pw > 0).any(): continue
        L = direction(light_az[:, l], light_el[:, l])[:, None]; lam = (N*L).sum(-1).clamp_min(0); s = torch.full_like(t, .02); vis = torch.ones_like(t); S0 = P+N*.012
        for _ in range(shadow): e = sc.sdf(S0+s[..., None]*L); vis = torch.where(e < 1e-3, torch.zeros_like(vis), vis); s = (s+e.clamp_min(.004)).clamp(max=4)
        H = F.normalize(L-d, dim=-1); spec = torch.where(hit, .12*(N*H).sum(-1).clamp_min(0)**24, torch.zeros_like(t)); img = img+pw*vis*(al*lam+spec*(lam > 0))
    return F.avg_pool2d(img.reshape(B, 1, n, n), aa)[:, 0]


def tonemap(x, exposure=1.6):
    """Filmic curve (Hable) + sRGB encoding + 8 bit; x: linear radiance."""
    f = lambda z: (z*(.15*z+.05)+.004)/(z*(.15*z+.5)+.06)-.0667; y = (f(exposure*2*x)/f(torch.tensor(5.6, device=x.device))).clamp(0, 1)
    y = torch.where(y <= .0031308, 12.92*y, 1.055*y.clamp_min(1e-9)**(1/2.4)-.055); return (y*255).round()/255
