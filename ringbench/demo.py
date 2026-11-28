"""Procedurally render native wood-sample exercise photographs."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .colour import linear_to_srgb
from .frame import Frame, Scene


TRAINING_SOURCE = "ringbench-rb7-known-endgrain-v1"
TRAINING_LABEL = "Wood section RB-7 · Synthetic softwood end grain"
WIDTH, HEIGHT = 450, 282


def wood_surface(variant):
    rng = np.random.default_rng(713)
    y, x = np.indices((HEIGHT,WIDTH))
    radial = np.hypot(x+37, (y-145)*1.13)
    margin = 423 + (2*np.cos(y*.052)).astype(int) - ((y-147)/66)**2
    natural_edge = (x>=22) & (x<=margin) & (y>=29) & (y<=245)
    first = (105,128,150,179,202,218,250,279,301,336,363,394,428,456,491)
    ripple = np.zeros_like(radial)
    early = np.zeros_like(radial)
    for i, edge in enumerate(first):
        period = edge - (first[i-1] if i else 84)
        distance = edge-radial - .6*np.sin(y*.042+i*.43)
        dark = np.exp(-((distance-1.5)/(1.6+i%3*.44))**2)
        ripple = np.maximum(ripple, dark)
        inside = (distance >= 0)&(distance<period)
        early[inside] = distance[inside]/period
    fine = .014*rng.standard_normal(radial.shape) + .013*np.sin(y*.73+x*.16)
    bright = np.array([.62,.43,.24]) + (.10*early+fine)[...,None]
    material = bright*(1-.78*ripple[...,None])
    rays = (np.abs(np.sin(np.arctan2(y-145,x+37)*87)) < .102) & (x>64)
    material[rays] *= .78
    photo = np.empty((HEIGHT,WIDTH,3),dtype=float)
    photo[:] = (.025,.029,.024)
    photo[natural_edge] = material[natural_edge]
    for cx,cy,rx,ry in ((199,94,8,6),(293,169,12,6),(356,98,10,6),(265,231,9,5)):
        mark = ((((x-cx)/rx)**2+((y-cy)/ry)**2)<=1)&natural_edge
        photo[mark]=(.77,.62,.08)
    split = (x>121)&(x<186)&(abs(y-181-.29*(x-121))<.85)&natural_edge
    photo[split] = (.028,.025,.02)
    if variant == 1:
        stripe = ((y>61)&(y<73)&natural_edge)
        photo[stripe] *= .83
    elif variant == 2:
        stain = (((x-308)/15)**2+((y-132)/11)**2 < 1)&natural_edge
        photo[stain] *= .54
        photo[natural_edge] += .025*np.sin(y[natural_edge]*.07)[:,None]
    elif variant == 3:
        photo[natural_edge]=np.array([.57,.35,.19])+(.07*np.sin(y[natural_edge]*.19+x[natural_edge]*.022))[:,None]
        figure = natural_edge & (abs(y-174-.10*(x-96))<2)
        photo[figure] *= .62
    return linear_to_srgb(photo)


def sample_photo(variant):
    result = Image.fromarray(wood_surface(variant))
    draw = ImageDraw.Draw(result)
    draw.text((21,10), "RB-7 / SYNTHETIC SOFTWOOD END GRAIN", fill=(181,184,154))
    for x in range(28,420,16):
        draw.line((x,259,x,265 if x%32==28 else 263),fill=(186,179,157))
    draw.line((28,266,412,266),fill=(151,150,134))
    return np.asarray(result)


def survey_frames():
    date = datetime(2026, 11, 19, 9, 45, tzinfo=timezone.utc)
    conditions = [
        ("RB-7 · End grain","reflected","endgrain"),
        ("RB-7 · Raking grain","raking","endgrain"),
        ("RB-7 · Repeat scan","reflected","endgrain"),
        ("RB-7 · Long grain","raking","sidegrain"),
    ]
    out = []
    for index,(name, light, face) in enumerate(conditions):
        measured = np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (2,3):
            measured[80:96,341:357] = False
        metadata = Scene.read({
            "name": name, "captured_at": (date+timedelta(minutes=6*index)).isoformat(),
            "instrument": "Synthetic end-grain camera", "orientation": "upright", "light_mode": light,
            "wood_type": "softwood", "grain_face": face, "mm_per_pixel": .02,
            "notes": "Procedural training section. Visible ring candidates are not dated growth years.",
        }, synthetic=True)
        out.append(Frame(sample_photo(index),measured,metadata))
    return out
