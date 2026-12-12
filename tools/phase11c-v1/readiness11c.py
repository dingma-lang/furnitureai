"""Read sealed cohort-level metadata only. Never open a reserved photograph."""
from collections import Counter
from panel import HERE,read,sha,check,publish

ROOT = HERE.parents[1]
MIDS = set('/m/02crq1 /m/01mzpv /m/04bcr3 /m/03ssj5 /m/01y9k5 /m/01s105 /m/0dtln'.split())


def inventory():
    pins = read(HERE.parent/'phase10e18-v1'/'inputs.json')
    def sealed(name):
        path = ROOT/name
        check(sha(path)==pins[name],'Ledger drift')
        return read(path)
    combined = sealed('data/lvis/image-pilots/phase8b-v1/combined-training-readiness.json')
    pilot = sealed('data/open-images/image-pilots/phase5-v1/screening-final-v1/screening.json')
    reserved = [p for p in pilot['images'] if p['proposed_split']=='frozen_evaluation']
    eligible = [p for p in reserved if p['eligibility_status']=='provisional_candidate']
    histogram = Counter(str(len(MIDS.intersection(p['native_image_level_labels']))) for p in eligible)
    base = read(ROOT/'reports/phase10e15-v1/existing-room-inventory.json')
    intake = ROOT/'data/licensed-rooms/image-pilots/modern-room-screening-v1/intake'
    empty = [read(intake/(x+'.json')) for x in ('150832261','178637758','195256255')]
    check(len(reserved)==60 and len(eligible)==18 and histogram['7']==0,'Recheck reserved scope offline')
    check(combined['no_full_seven_class_completeness_claim'] and
          not combined['physical_scene_or_product_independence_verified'] and
          not base['modern_fully_annotated_independent_acceptance_images_verified_for_this_pilot']
          and all(not r['annotations'] and not r['annotations_active'] for r in empty)
          and not (ROOT/'data/licensed-rooms/private-intake/phase10e17-v1').exists(),
          'Updated evidence requires qualification')
    return dict(historical={k:v['images'] for k,v in combined['split_totals'].items()},
                frozen_slots=dict(Counter(p['eligibility_status'] for p in reserved)),
                provisional_native_mid_counts=dict(histogram),inactive_modern=3,
                qualified_for_complete_seven_class_independent_evaluation=0)


if __name__=='__main__':
    report = inventory()
    print(report)
    publish('readiness.json',report)
