//! The core stays portable: it builds with no audio device and no macOS SDK
//! (ADR 0002). It is `no_std`, and this test keeps it free of dependencies,
//! so no audio library or platform crate comes in through one.

#[test]
fn the_core_depends_on_nothing() {
    let lockfile = include_str!("../../Cargo.lock");
    let core = lockfile
        .split("[[package]]")
        .find(|entry| entry.contains("name = \"speaker-correction-core\""))
        .expect("the core is in the workspace lockfile");

    assert!(
        !core.contains("dependencies"),
        "the core must not depend on another crate:{core}"
    );
}
