# Setup guide

How to set up the room for measuring. William asked for this alongside the [at-home checklist](at-home-checklist.md). It draws on [measurement.md](../03-architecture/measurement.md) and [hardware on hand](../06-research/hardware-on-hand.md). Where the plan has not settled something, the step says so and names the open item.

Last updated 2026-12-04, thirteenth round

## Speakers

1. Place the two speakers and the seat in an equilateral triangle: the distance between the speakers equals the distance from each speaker to the listening position (A-12).
2. Put the tweeters at seated ear height and aim them at the head. These speakers are uneven up and down, because the woofer and tweeter are stacked. Above or below the tweeter's height, their sound can partly cancel. See [vertical lobing](../GLOSSARY.md#vertical-lobing).
3. Place left and right symmetrically: same height, same distance, same angle.
4. Set the HF and LF switches on the back of each speaker to 0 dB and leave them there.
5. Leave the rear gain knobs where William set them (D-21, P-18).

## Interface and computer

1. Turn the interface's Mix knob fully to Playback.
2. Turn software monitoring off. Otherwise the timing mic's signal reaches the speakers.
3. Keep the AudioBox iTwo output knob at its upper stop (D-21, P-18).
4. Send system alert sounds to the computer's own speakers, not the interface (D-28).
5. For collection, have the measurement program hold the interface with [exclusive access](../GLOSSARY.md#exclusive-access), and mute the computer's own speakers (P-26).
6. Estimate the level at full scale from a quieter signal with the UMIK-1. See the [SPL measurement](../03-architecture/measurement.md#estimating-the-full-scale-level) (Q-06).

## The listening volume

The listening volume is a 30 cm cube. Its centre is where the middle of the head is when seated upright. The size is a starting value (Q-04).

1. Sit upright in the chair. Measure seated ear height from the floor.
2. Mark the centre point: the middle of the head at that height.
3. Measure the distance from the front of each tweeter to the centre point.
4. Write down the cube size and both speaker distances. The cross-feed frequency limit is computed from them (D-25).
5. The training points are the eight corners of the cube and its centre: nine in all. Each corner is 15 cm from the centre in each direction: left or right, forward or back, up or down.
6. Start with about four points between the training points, inside the cube. Reserve validation positions for choices and separate test positions for the final check (D-31). The exact places are open (Q-04). Write down where they are.

The points do not need to be placed exactly. A centimetre or two is fine. The plan stores one room response per point and does not compute anything between points. What matters is that the points lie inside the cube and that the cube's size and the speaker distances are written down.

A simple way to hit the points:

1. Put a tape mark on the floor for the stand's base at each point. If the stand has a boom arm, find each base position once with a plumb line hanging from the mic tip.
2. Mark three heights on the stand: the bottom, middle and top of the cube.

## Mics

This is Claude's mounting guidance, to test on the rig (P-11, D-19).

1. Mount the UMIK-1 vertically, tip up, with the tip at the measurement point.
2. Use the UMIK-1's 90° calibration file for its serial number (P-16).
3. Mount the PreSonus M7 condenser on the same stand, 20 to 30 cm below the UMIK-1’s tip and slightly behind it as seen from the speakers. William confirmed the mic model in the twentieth round (Q-19).
4. Aim the condenser's front at the midpoint between the speakers. Never put it between the UMIK-1 and either speaker.
5. Move both mics together from point to point. Never move one relative to the other during a take.
6. Record both with the operating system's drift correction turned off.
7. Once, before the first real takes: record a sweep with the condenser in place and one with it removed. The difference shows how much the condenser disturbs the measurement.

## Room

1. Leave the chair in place and upright.
2. Close doors and windows.
3. Keep the furniture as it is when listening.
4. Turn off noisy appliances and ventilation where possible.
5. Nobody moves in the room during a take.

## Before each take

1. Check that the computer's own speakers are still muted (P-26).
2. Place the mics and leave the room. The [agent](../GLOSSARY.md#agent) runs the takes (P-25).
3. When the agent says the mics need moving, re-enter only after the measurement program reports that playback has stopped. Move the mics, leave, and tell the agent to continue. The agent reaches William through [Remote Control](../GLOSSARY.md#remote-control) on his phone and asks an explicit question when the mics need moving (Q-23). Keep the computer awake.
4. Let the speakers and the room settle after moving the stand or leaving the room. No fixed waiting time is set yet.
5. The program plays a short, quiet [wake step](../GLOSSARY.md#wake-step) before every take and checks that each speaker woke. The speakers mute themselves after 30 minutes of silence and take a second or two to wake. A speaker that stays asleep stops the take before it starts.
6. Check the level against the ceiling with the UMIK-1's level reading (D-24). The range of test levels is open (Q-06).

## Safety

1. No measurement plays louder than the chosen ceiling (D-24). At the fixed gain, digital full scale is the hard ceiling (D-27).
2. Loud runs happen with nobody in the room or with hearing protection (D-24).
3. If the mic level is above the ceiling or clearly different from what the agent expected, playback stops and the agent is told (D-29).
4. The playback function checks every signal before it plays (P-27). The peak limit is full scale. The sustained limits keep test sounds from loading the woofer or the tweeter harder than the loudest music does. Their starting values are agreed (P-28). Measurements on William's music excerpts replace them before the first take (Q-24). Keep held tones at or above 45 Hz. See [level limits](../03-architecture/level-limits.md).

For the level check, use music-shaped noise in the tweeter's range above 2.6 kHz (D-22, P-28). See [level check and hearing safety](../03-architecture/measurement.md#level-check-and-hearing-safety-d-22-d-24).
