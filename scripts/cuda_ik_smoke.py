"""Isolated CUDA probe using the same Warp kernel as dense phase IK."""

def run_probe(expected_uuid):
    import mujoco
    import numpy as np
    import warp as wp

    from humanoidverse.deploy_gripper.gpu_batched_fk import BatchedRobotFK

    device = wp.get_device("cuda:0")
    if device.uuid.lower() != expected_uuid.lower():
        raise RuntimeError(f"Unexpected CUDA device {device.uuid}, expected {expected_uuid}")
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><freejoint/><geom size=".05"/>
        <body><joint name="pivot" axis="0 0 1"/><geom size=".05"/>
        <site name="tip" pos=".2 0 0"/></body></body></worldbody></mujoco>
    """)
    fk = BatchedRobotFK(model, [{"kind": "site", "name": "tip"}], ["pivot"],
                        batch_size=2, device=device.alias)
    fk.upload(np.zeros((2, 3)), np.tile([1., 0., 0., 0.], (2, 1)),
              np.array([[0.], [np.pi / 2]]))
    fk.launch()
    positions, _ = fk.download()
    np.testing.assert_allclose(positions[:, 0], [[.2, 0., 0.], [0., .2, 0.]],
                               rtol=0., atol=1e-11)
    return {"ok": True, "uuid": device.uuid, "name": device.name, "warp": wp.__version__}
