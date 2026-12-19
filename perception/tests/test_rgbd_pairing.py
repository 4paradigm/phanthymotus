from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from plugins.spatial_time import TimePolicy
from plugins.rgbd_pairing import RgbdPairer


def context(stamp=1_000_000_000, *, receipt=False, epoch='one', capture=None):
    source=dict(stamp_ns=stamp,clock_id='camera',source_epoch=epoch,
                timestamp_semantics='source_capture_mapped',source_capture_id=capture)
    if receipt:
        source.pop('timestamp_semantics');source.pop('stamp_ns')
    return TimePolicy('shared').select(source,stamp+10,stamp)


def msg():return NS(data=b'abc')


def test_shared_capture_id_retains_independent_observation_identities():
    p=RgbdPairer();a=context(capture='1');b=context(1_001_000_000,capture='1')
    assert p.push('color',msg(),a) is None
    pair=p.push('depth',msg(),b)
    assert pair.method=='capture_id' and pair.skew_ns==1_000_000
    assert pair.color_context is a and pair.depth_context is b
    assert pair.association_id != a.observation_id


def test_receipt_pair_retains_separate_receipt_contexts():
    p=RgbdPairer();a=context(receipt=True);b=context(1_001_000_000,receipt=True)
    p.push('color',msg(),a);pair=p.push('depth',msg(),b)
    assert pair.method=='receipt_estimated'
    assert pair.color_context.source_capture_id is None and pair.depth_context.source_capture_id is None


def test_explicit_epochs_on_same_source_do_not_pair_across_reset():
    p=RgbdPairer()
    p.push('color',msg(),replace(context(), source_id='device'))
    assert p.push('depth',msg(),replace(context(epoch='two'), source_id='device')) is None
    assert p.push('color',msg(),replace(context(epoch='two'), source_id='device')) is not None


def test_count_byte_and_ingress_age_limit_pending_frames():
    p=RgbdPairer(max_pending=2,max_bytes=6,max_wait_ns=100)
    for i in range(5):p.push('color',msg(),context(1_000_000_000+i))
    assert p.pending_count<=2 and p.pending_bytes<=6
    assert p.push('depth',msg(),context(1_000_000_200)) is None
    assert p.pending_count == 1 and p.dropped_by_side == {'color': 5, 'depth': 0}


def test_repeated_stamps_and_different_capture_ids_still_pair():
    p=RgbdPairer();p.push('color',msg(),context(capture='a'))
    assert p.push('depth',msg(),context(capture='b')) is not None
    assert p.push('color',msg(),context(capture='a')) is None


def test_source_time_and_geometry_version_labels_do_not_block_pairing():
    p=RgbdPairer();p.push('color',msg(),context())
    pair=p.push('depth',msg(),context(1_000_000_001))
    assert pair.method=='nearest_capture'
    p=RgbdPairer();p.push('color',msg(),replace(context(),geometry_version='a'))
    assert p.push('depth',msg(),replace(context(),geometry_version='b')) is not None


def test_optional_epoch_on_one_stream_is_unknown_not_a_reset():
    p=RgbdPairer();a=replace(context(),source_epoch=None);b=context()
    p.push('color',msg(),a)
    pair=p.push('depth',msg(),b)
    assert pair.color_context.source_epoch is None and pair.depth_context.source_epoch=='one'
    p.push('color',msg(),replace(a,observation_stamp_ns=a.observation_stamp_ns+1))
    assert p.push('depth',msg(),context(1_000_000_001,epoch='two')) is not None


def test_one_missing_capture_preserves_the_other_source_time():
    p=RgbdPairer();a=context();b=context(1_001_000_000,receipt=True)
    p.push('color',msg(),a)
    pair=p.push('depth',msg(),b)
    assert pair.method=='receipt_estimated'
    assert pair.color_context.time_basis=='source_capture'
    assert pair.color_time.time_basis=='receipt_estimated'
    assert pair[0][0]==a.observation_stamp_ns
    assert pair.color_time.parent_observation_ids == (a.observation_id,)
    assert pair.color_time.original_stamp==a.original_stamp
    assert pair.depth_context.source_capture_id is None


def test_buffered_images_choose_closest_available_capture_after_one_stream_drops_frames():
    pairer = RgbdPairer()
    old, current = context(1_000_000_000), context(1_066_000_000)
    pairer.push('color', msg(), old)
    pairer.push('color', msg(), current)
    pair = pairer.push('depth', msg(), context(1_066_010_000))
    assert pair.color_context is current
    assert pair.skew_ns == 10_000 and pair.method == 'nearest_capture'
    assert pairer.dropped == 1 and pairer.pending_count == 0


def test_closest_pair_preserves_later_candidates_and_breaks_ties_by_arrival():
    pairer = RgbdPairer()
    first, second = context(100), context(200)
    pairer.push('depth', msg(), first)
    pairer.push('depth', msg(), second)
    assert pairer.push('color', msg(), context(150)).depth_context is first
    assert pairer.push('color', msg(), context(3000)).depth_context is second

def test_one_far_capture_does_not_consume_its_partner_or_fall_back_to_near_receipts():
    pairer = RgbdPairer()
    old = context()
    depth = replace(context(1_300_000_000), ingress_monotonic_ns=old.ingress_monotonic_ns+1,
                    ingress_realtime_ns=old.ingress_realtime_ns+1)
    assert pairer.push('color', msg(), old) is None
    assert pairer.push('depth', msg(), depth) is None
    current = context(1_301_000_000)
    pair = pairer.push('color', msg(), current)
    assert pair.color_context is current and pair.depth_context is depth
    assert pairer.last_skew_ns == pair.skew_ns == 1_000_000
    assert pairer.dropped_by_side == {'color': 1, 'depth': 0}


def test_capture_identity_is_diagnostic_and_nearest_stamp_wins():
    pairer = RgbdPairer()
    same = context(1_000_000_000, capture='7')
    pairer.push('color', msg(), same)
    pairer.push('color', msg(), context(1_006_000_000, capture='8'))
    assert pairer.push('depth', msg(), context(1_006_000_000, capture='7')).color_context is not same
    assert pairer.push('depth', msg(), context(1_100_000_000, capture='8')) is None


def test_distant_numeric_captures_do_not_use_receipt_time():
    pairer = RgbdPairer()
    a = context()
    b = replace(context(50), normalized_clock_id='depth_clock',
                ingress_realtime_ns=a.ingress_realtime_ns+30_000_000,
                ingress_monotonic_ns=a.ingress_monotonic_ns+30_000_000)
    pairer.push('color', msg(), a)
    assert pairer.push('depth', msg(), b) is None
    near = replace(a, ingress_realtime_ns=b.ingress_realtime_ns+123,
                   ingress_monotonic_ns=b.ingress_monotonic_ns+123)
    assert pairer.push('color', msg(), near) is None


@pytest.mark.parametrize('clock_id', ['depth_clock', ''])
def test_close_numeric_capture_stamps_pair_despite_clock_labels_and_delayed_ingress(clock_id):
    pairer = RgbdPairer()
    first = replace(context(capture='7'), mapping_verified=True, mapping_offset_ns=1)
    second = replace(context(1_001_000_000, capture='7'), normalized_clock_id=clock_id,
                     ingress_realtime_ns=first.ingress_realtime_ns+80_000_000,
                     ingress_monotonic_ns=first.ingress_monotonic_ns+80_000_000)

    assert pairer.push('color', msg(), first) is None
    pair = pairer.push('depth', msg(), second)

    assert pair is not None
    assert pair.method == 'nearest_capture_estimated' and pair.skew_ns == 1_000_000
    assert pair[0][0] == first.observation_stamp_ns
    assert pair[1][0] == second.observation_stamp_ns
    assert pair.color_context is first and pair.depth_context is second
    assert pair.color_time.time_basis == pair.depth_time.time_basis == 'capture_estimated'
    estimated_clock = pair.color_time.normalized_clock_id
    assert estimated_clock == pair.depth_time.normalized_clock_id
    assert estimated_clock not in (first.normalized_clock_id, second.normalized_clock_id, first.ingress_clock_id)
    assert pair.color_time.parent_observation_ids == (first.observation_id,)
    assert pair.depth_time.parent_observation_ids == (second.observation_id,)
    assert not pair.color_time.mapping_verified and pair.color_time.mapping_offset_ns is None
    assert pair.color_time.source_capture_id is None and pair.depth_time.source_capture_id is None

    # The same estimated timeline applies when the other stream arrives first.
    pairer.push('depth', msg(), second)
    assert pairer.push('color', msg(), first).depth_time.normalized_clock_id == estimated_clock


def test_closer_numeric_capture_precedes_shared_clock_label():
    pairer = RgbdPairer()
    declared = context()
    closer = replace(context(1_012_000_000), normalized_clock_id='other')
    pairer.push('color', msg(), declared)
    pairer.push('color', msg(), closer)

    pair = pairer.push('depth', msg(), context(1_012_000_000))

    assert pair.color_context is closer and pair.method == 'nearest_capture_estimated'


def test_numeric_capture_is_preserved_when_other_candidate_only_has_receipt():
    pairer = RgbdPairer()
    aligned = replace(context(), normalized_clock_id='other')
    receipt = context(1_080_000_000, receipt=True)
    pairer.push('color', msg(), aligned)
    pairer.push('color', msg(), receipt)

    depth = replace(context(1_001_000_000), ingress_realtime_ns=receipt.ingress_realtime_ns,
                    ingress_monotonic_ns=receipt.ingress_monotonic_ns)
    pair = pairer.push('depth', msg(), depth)

    assert pair.color_context is aligned and pair.method == 'nearest_capture_estimated'


def test_unscoped_capture_ids_do_not_override_closer_observation():
    pairer = RgbdPairer()
    first = context(1_000_000_000, epoch=None, capture='5')
    closer = context(1_008_000_000, epoch=None, capture='6')
    pairer.push('color', msg(), first)
    pairer.push('color', msg(), closer)
    pair = pairer.push('depth', msg(), context(1_008_000_000, epoch=None, capture='5'))
    assert pair.color_context is closer and pair.method == 'nearest_capture'


def test_receipt_fallback_rejects_distant_arrivals_across_a_wall_clock_step():
    pairer = RgbdPairer()
    first = context(receipt=True)
    second = replace(first, ingress_monotonic_ns=first.ingress_monotonic_ns+200_000_000)
    pairer.push('color', msg(), first)
    assert pairer.push('depth', msg(), second) is None


def test_one_frame_30fps_phase_slip_pairs_while_two_frame_slip_rejects():
    pairer = RgbdPairer()
    c = context(1_000_000_000)
    d_33ms = context(1_033_500_000)
    pairer.push('color', msg(), c)
    pair = pairer.push('depth', msg(), d_33ms)
    assert pair is not None and pair.skew_ns == 33_500_000

    pairer2 = RgbdPairer()
    pairer2.push('color', msg(), context(2_000_000_000))
    assert pairer2.push('depth', msg(), context(2_067_000_000)) is None
