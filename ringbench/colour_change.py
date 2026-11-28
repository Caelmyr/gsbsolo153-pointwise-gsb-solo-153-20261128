"""Sample matched original colour channels and report direct Lab changes."""

import numpy as np

from .colour import rgb_lab
from .cover import share
from .registration import fit_registration
from .spatial import read_polygon, warp
from .values import InputError, rounded, value_range


def matched_lab(first,second,params):
    polygon,check=read_polygon(params.get("points"),first.shape)
    matrix,fit=fit_registration(first,second,params)
    a=rgb_lab(first.rgb)
    b=rgb_lab(second.rgb)
    reprojection=[]
    second_has=np.ones(first.shape,dtype=bool)
    for n in range(3):
        converted,weight=warp(b[...,n],second.valid,matrix,first.shape,.98)
        second_has &= np.isfinite(converted)
        reprojection.append(converted)
    common=check & first.valid & second_has
    count=int(common.sum())
    if count < 5:
        raise InputError("Colour change needs at least five measured positions from both source photos.")
    old=a
    fresh=np.stack(reprojection,axis=-1)
    shift=fresh-old
    magnitude=np.linalg.norm(shift,axis=-1)
    visibility=value_range(params.get("minimum_delta",8),"Minimum Lab change",.05,90)
    significant=common & (magnitude>=visibility)
    luma=shift[...,0]
    contrast=np.linalg.norm(shift[...,1:],axis=-1)
    purely_light=significant & (contrast<np.abs(luma)*.5)
    many=np.abs(luma)<contrast*.5
    mostly_colour=significant & many
    sample=magnitude[common]
    relative=np.median(shift[common],axis=0)
    changes=[{
        "cue":item,"median":rounded(value,4),
        "p90_absolute":rounded(np.percentile(np.abs(shift[...,n][common]),90),4),
    } for n,(item,value) in enumerate(zip(("Lightness","Green/red","Blue/yellow"),relative,strict=True))]
    # A position is collectable only when both original photos carry a full-range
    # reading there: any clipped primary channel (original value 255) excludes it.
    first_clipped=np.any(first.rgb >= 255, axis=-1) & first.valid
    second_clip_raw=np.any(second.rgb >= 255, axis=-1) & second.valid
    warped_clip,clip_weight=warp(second_clip_raw.astype(float),second.valid,matrix,first.shape,.98)
    second_clipped=np.isfinite(warped_clip) & (warped_clip > 0)
    clipped=check & (first_clipped | second_clipped)
    collectable=common & ~clipped
    collectable_count=int(collectable.sum())
    if collectable_count < 5:
        raise InputError("Colour change needs at least five measured, unclipped positions in the selected box.")
    collectable_significant=collectable & (magnitude>=visibility)
    collectable_share=share(int(collectable_significant.sum()),collectable_count)
    required_share=value_range(params.get("minimum_collectable_share",.5),"Minimum collectable change share",0,1)
    enough_collectable=bool(collectable_share is not None and collectable_share>=required_share)
    decision_reason=("Enough measured, unclipped positions reach the colour-change threshold."
                     if enough_collectable
                     else "Too few unclipped measured positions reach the colour-change threshold; clipped highlights are excluded.")
    return {
        "title":"Matched photo colour change","annotation":polygon.tolist(),
        "statistics":{"common_measured_pixels":count,"measurable_share":rounded(count/max(1,check.sum()),5),
                      "changed_pixels":int(significant.sum()),"largely_light":int(purely_light.sum()),
                      "largely_chromatic":int(mostly_colour.sum()),
                      "median_delta_lab":rounded(np.median(sample),4),"p90_delta_lab":rounded(np.percentile(sample,90),4),
                      "collectable_pixels":collectable_count,"clipped_pixels":int(clipped.sum()),
                      "collectable_changed_pixels":int(collectable_significant.sum()),
                      "collectable_change_share":collectable_share},
        "changes":changes,"matrix":matrix.tolist(),"registration":fit,
        "decision":{"usable":enough_collectable,"reason":decision_reason,
                    "minimum_collectable_share":rounded(required_share,5)},
        "legend":"This is a registered optical comparison; differences in appearance may include changing daylight. "
                 "The collectable-change share ignores positions where either original photo has a clipped 255 channel.",
    }, {"main":np.where(common,magnitude,np.nan),"support":common,"unusual":significant,
        "lightness_delta":luma,"chromatic_delta":contrast,"shade":purely_light,
        "clipping":clipped & common}
