"""Focused task-manipulation mixin extracted from the public facade."""

from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_common import *  # noqa: F401,F403

class TaskManipulationRoundtripMixin:
    def _start_roundtrip_sequential_local_place(
        self,
        state: dict[str, Any],
    ) -> bool:
        """Choose and track a table placement or open-container drop target."""

        try:
            from scripts.append_grasp_ik_motion_segment import (
                append_grasp_ik_motion_segment,
            )
            from scripts.solve_grasp_root_ik_g1 import (
                VLA_PICKER_DOF_NAMES,
                refine_grasp_ik_at_fixed_root,
            )
            from humanoidverse.deploy_gripper.motion_reference_postprocess import (
                G1_LOWER_BODY_JOINTS,
            )

            metadata_path = self._resolve_runtime_path(state["scene_metadata_path"])
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            objects = {
                str(item.get("name")): item
                for item in metadata.get("scene_graph", {}).get("objects", [])
            }
            physical_object = objects.get(str(state["pick_object_target_name"]))
            target_marker = objects.get(str(state["place_object_target_name"]))
            if not isinstance(physical_object, dict) or not isinstance(target_marker, dict):
                raise ValueError("sequential placement object metadata is incomplete")
            transport_transform = state.get("transport_grasp_constraint")
            if not isinstance(transport_transform, dict):
                transport_transform = state.get("physical_transport_transform")
            if not isinstance(transport_transform, dict):
                raise ValueError("sequential placement has no measured grasp transform")

            live_root_position = np.asarray(self.pos, dtype=np.float64).copy()
            live_root_yaw = float(np.asarray(self.rpy, dtype=np.float64)[2])
            # Keep the achieved XY/Z and yaw fixed. Instantaneous policy
            # roll/pitch is a tracking residual, not part of the table stance;
            # feeding it into every whole-body IK makes an otherwise identical
            # placement unnecessarily expensive and commands the residual back.
            live_root_quaternion_xyzw = np.asarray(
                [
                    0.0,
                    0.0,
                    np.sin(0.5 * live_root_yaw),
                    np.cos(0.5 * live_root_yaw),
                ],
                dtype=np.float64,
            )
            leg = str(state.get("roundtrip_leg", "outbound"))
            leg_reference_root_advance_env = (
                "ROUNDTRIP_RETURN_SEQUENTIAL_PLACE_REFERENCE_ROOT_ADVANCE_M"
                if leg == "return"
                else "ROUNDTRIP_OUTBOUND_SEQUENTIAL_PLACE_REFERENCE_ROOT_ADVANCE_M"
            )
            reference_root_advance_m = float(
                os.environ.get(
                    leg_reference_root_advance_env,
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_PLACE_REFERENCE_ROOT_ADVANCE_M",
                        "0.0",
                    ),
                )
            )
            planned_root_position = live_root_position.copy()
            planned_root_position[:2] += reference_root_advance_m * np.asarray(
                [np.cos(live_root_yaw), np.sin(live_root_yaw)], dtype=np.float64
            )
            target_quaternion_wxyz = quat_normalize_wxyz(
                target_marker.get("pose", {}).get(
                    "quaternion", target_marker.get("quaternion", [1.0, 0.0, 0.0, 0.0])
                )
            )
            target_yaw = float(
                sRot.from_quat(
                    np.asarray(target_quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
                ).as_euler("xyz")[2]
            )
            upright_quaternion_wxyz = [
                float(np.cos(0.5 * target_yaw)),
                0.0,
                0.0,
                float(np.sin(0.5 * target_yaw)),
            ]
            destination_container = str(
                metadata.get("targets", {}).get("destination_container", "")
            ).strip()
            container_drop = bool(destination_container)
            orientation_prefix = (
                "ROUNDTRIP_RETURN_PLACE_REFERENCE"
                if leg == "return"
                else "ROUNDTRIP_OUTBOUND_PLACE_REFERENCE"
            )
            reference_orientation_bias_deg = np.asarray(
                [
                    float(os.environ.get(f"{orientation_prefix}_ROLL_BIAS_DEG", "0.0")),
                    float(os.environ.get(f"{orientation_prefix}_PITCH_BIAS_DEG", "0.0")),
                    float(os.environ.get(f"{orientation_prefix}_YAW_BIAS_DEG", "0.0")),
                ],
                dtype=np.float64,
            )
            if container_drop:
                live_object_pose = self._get_pick_place_live_object_pose(
                    str(state["pick_object_target_name"])
                )
                if not isinstance(live_object_pose, dict):
                    raise ValueError(
                        "open-container placement requires the live physical object pose"
                    )
                # A container drop does not need the bottle to be twisted back to
                # vertical. Preserve the achieved friction-only grasp orientation
                # while generating the next tracked motion segment.
                reference_object_quaternion_wxyz = quat_normalize_wxyz(
                    live_object_pose["quaternion_wxyz"]
                )
                reference_orientation_bias_deg = np.zeros(3, dtype=np.float64)
            else:
                upright_rotation = sRot.from_quat(
                    np.asarray(upright_quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
                )
                reference_object_rotation = upright_rotation * sRot.from_euler(
                    "xyz", reference_orientation_bias_deg, degrees=True
                )
                reference_object_xyzw = reference_object_rotation.as_quat()
                reference_object_quaternion_wxyz = reference_object_xyzw[
                    [3, 0, 1, 2]
                ].tolist()
            release_clearance_m = float(
                os.environ.get("ROUNDTRIP_RETURN_RELEASE_CLEARANCE_M", "0.02")
                if str(state.get("roundtrip_leg")) == "return"
                else os.environ.get("ROUNDTRIP_RELEASE_CLEARANCE_M", "0.02")
            )
            if destination_container:
                candidates = open_container_drop_candidates(
                    metadata,
                    container_name=destination_container,
                    object_size=physical_object.get("size", [0.08, 0.08, 0.25]),
                    release_clearance_m=release_clearance_m,
                )
            else:
                candidates = upright_tabletop_place_candidates(
                    metadata,
                    table_name=str(state["place_table_name"]),
                    root_position=live_root_position,
                    object_size=physical_object.get("size", [0.08, 0.08, 0.25]),
                    edge_margin_m=float(
                        os.environ.get(
                            "ROUNDTRIP_SEQUENTIAL_TABLE_EDGE_MARGIN_M", "0.06"
                        )
                    ),
                    release_clearance_m=release_clearance_m,
                )

            live_dof_by_name = {
                str(name): float(value)
                for name, value in zip(self.dof_names, np.asarray(self.q))
            }
            for dof_name in VLA_PICKER_DOF_NAMES:
                if dof_name in live_dof_by_name:
                    continue
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, str(dof_name)
                )
                if joint_id < 0:
                    raise ValueError(
                        f"live sequential placement joint {dof_name!r} is unavailable"
                    )
                live_dof_by_name[dof_name] = float(
                    self.data.qpos[int(self.model.jnt_qposadr[joint_id])]
                )
            live_full_dof = np.asarray(
                [live_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                dtype=np.float64,
            )
            gripper_side = str(state["gripper_side"])
            site_name = f"{gripper_side}_gripper_center"
            live_gripper_position = None
            live_gripper_quaternion_wxyz = None
            if container_drop:
                gripper_site_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SITE, site_name
                )
                if gripper_site_id < 0:
                    raise ValueError(
                        f"open-container placement site {site_name!r} is unavailable"
                    )
                live_gripper_position = np.asarray(
                    self.data.site_xpos[gripper_site_id], dtype=np.float64
                ).copy()
                live_gripper_rotation = np.asarray(
                    self.data.site_xmat[gripper_site_id], dtype=np.float64
                ).reshape(3, 3)
                live_gripper_xyzw = sRot.from_matrix(
                    live_gripper_rotation
                ).as_quat()
                live_gripper_quaternion_wxyz = live_gripper_xyzw[
                    [3, 0, 1, 2]
                ]
            best: dict[str, Any] | None = None
            diagnostics: list[dict[str, Any]] = []
            # Candidate 0 is the near-side center and candidates 1/2 are its
            # mirrored tangent slots.  Choose the slot in the active hand's
            # robot-local half-plane, rather than assuming a fixed world-Y
            # sign (the return stance faces the opposite direction).
            root_xy = live_root_position[:2]
            root_world_from_local = np.asarray(
                [
                    [np.cos(live_root_yaw), -np.sin(live_root_yaw)],
                    [np.sin(live_root_yaw), np.cos(live_root_yaw)],
                ],
                dtype=np.float64,
            )
            near_slot_indices = list(range(min(3, len(candidates))))
            local_lateral_by_index = {
                index: float(
                    (
                        root_world_from_local.T
                        @ (
                            np.asarray(
                                candidates[index]["support_object_position"][:2],
                                dtype=np.float64,
                            )
                            - root_xy
                        )
                    )[1]
                )
                for index in near_slot_indices
            }
            hand_sign = -1.0 if gripper_side == "right" else 1.0
            natural_index = max(
                near_slot_indices,
                key=lambda index: hand_sign * local_lateral_by_index[index],
            )
            opposite_index = min(
                near_slot_indices,
                key=lambda index: hand_sign * local_lateral_by_index[index],
            )
            remaining_indices = [
                index
                for index in near_slot_indices
                if index not in {natural_index, opposite_index}
            ]
            preferred_indices = [natural_index, *remaining_indices]
            if opposite_index not in preferred_indices:
                preferred_indices.append(opposite_index)
            ordered_candidates = [candidates[index] for index in preferred_indices]
            ordered_candidates.extend(candidates[3:])
            max_ik_candidates = max(
                1,
                int(
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_MAX_IK_CANDIDATES", "1"
                    )
                ),
            )
            for candidate_index, candidate in enumerate(
                ordered_candidates[:max_ik_candidates]
            ):
                hover_position = np.asarray(
                    candidate["hover_object_position"], dtype=np.float64
                )
                if container_drop:
                    # Re-measure the hand/object transform at this physical
                    # checkpoint. Long friction-only carries can microslip, so
                    # reconstructing the endpoint from the original pickup
                    # transform creates a discontinuous wrist target. A shared
                    # translation preserves the exact achieved grasp attitude.
                    gripper_position = live_gripper_position + (
                        hover_position - live_object_pose["position"]
                    )
                    gripper_quaternion_wxyz = (
                        live_gripper_quaternion_wxyz.copy()
                    )
                else:
                    gripper_position, gripper_quaternion_wxyz = (
                        transport_gripper_pose_for_object_target(
                            hover_position,
                            reference_object_quaternion_wxyz,
                            transport_transform.get("relative_position"),
                            transport_transform.get("relative_quaternion_wxyz"),
                        )
                    )
                try:
                    ik_result = refine_grasp_ik_at_fixed_root(
                        root_position=planned_root_position,
                        root_yaw_rad=live_root_yaw,
                        root_quaternion_xyzw=live_root_quaternion_xyzw,
                        base_dof=live_full_dof,
                        target_site_position=gripper_position,
                        target_quaternion_wxyz=gripper_quaternion_wxyz,
                        target_site_name=site_name,
                        gripper_side=gripper_side,
                        max_waist_roll_rad=float(
                            state.get("ik_max_waist_roll_rad", 0.005)
                        ),
                        max_waist_pitch_rad=float(
                            state.get("ik_max_waist_pitch_rad", 0.45)
                        ),
                        max_waist_yaw_rad=float(
                            os.environ.get(
                                "ROUNDTRIP_SEQUENTIAL_MAX_WAIST_YAW_RAD", "0.30"
                            )
                        ),
                        ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                        rotation_weight=float(
                            os.environ.get(
                                "ROUNDTRIP_CONTAINER_ROTATION_WEIGHT",
                                "0.30",
                            )
                            if container_drop
                            else state.get(
                                "roundtrip_place_route_terminal_rotation_weight", 1.20
                            )
                        ),
                    )
                except Exception as exc:
                    diagnostics.append(
                        {"candidate_index": candidate_index, "error": str(exc), **candidate}
                    )
                    continue
                position_error = float(ik_result.get("position_error_m", float("inf")))
                rotation_error = float(
                    ik_result.get("rotation_error_deg", float("inf"))
                )
                solved_site_position = np.asarray(
                    ik_result.get("site_position", [np.nan, np.nan, np.nan]),
                    dtype=np.float64,
                )
                joint_delta = float(
                    np.linalg.norm(np.asarray(ik_result["dof"]) - live_full_dof)
                )
                predicted_object_position = None
                predicted_object_quaternion_wxyz = None
                predicted_object_aabb_half_size = None
                container_position_safe = None
                if container_drop:
                    container_object = objects.get(destination_container)
                    containment = (
                        container_object.get("containment")
                        if isinstance(container_object, dict)
                        else None
                    )
                    if not isinstance(containment, dict):
                        raise ValueError(
                            f"open container {destination_container!r} has no bounds"
                        )
                    containment_lower = np.asarray(
                        containment.get("min"), dtype=np.float64
                    )
                    containment_upper = np.asarray(
                        containment.get("max"), dtype=np.float64
                    )
                    object_half = 0.5 * np.asarray(
                        physical_object.get("size", [0.08, 0.08, 0.25]),
                        dtype=np.float64,
                    )
                    predicted_object_position = hover_position + (
                        solved_site_position - np.asarray(gripper_position)
                    )
                    live_object_rotation = sRot.from_quat(
                        np.asarray(
                            live_object_pose["quaternion_wxyz"], dtype=np.float64
                        )[[1, 2, 3, 0]]
                    )
                    live_gripper_rotation = sRot.from_quat(
                        np.asarray(
                            live_gripper_quaternion_wxyz, dtype=np.float64
                        )[[1, 2, 3, 0]]
                    )
                    solved_gripper_quaternion_wxyz = np.asarray(
                        ik_result.get("site_quaternion_wxyz"), dtype=np.float64
                    )
                    solved_gripper_rotation = sRot.from_quat(
                        solved_gripper_quaternion_wxyz[[1, 2, 3, 0]]
                    )
                    predicted_object_rotation = solved_gripper_rotation * (
                        live_gripper_rotation.inv() * live_object_rotation
                    )
                    predicted_object_aabb_half_size = (
                        np.abs(predicted_object_rotation.as_matrix()) @ object_half
                    )
                    predicted_object_xyzw = predicted_object_rotation.as_quat()
                    predicted_object_quaternion_wxyz = predicted_object_xyzw[
                        [3, 0, 1, 2]
                    ]
                    xy_margin = 0.001
                    container_position_safe = bool(
                        np.all(
                            predicted_object_position[:2]
                            >= containment_lower[:2]
                            + predicted_object_aabb_half_size[:2]
                            + xy_margin
                        )
                        and np.all(
                            predicted_object_position[:2]
                            <= containment_upper[:2]
                            - predicted_object_aabb_half_size[:2]
                            - xy_margin
                        )
                        and predicted_object_position[2]
                        - predicted_object_aabb_half_size[2]
                        >= containment_upper[2] + 0.005
                    )
                    accepted = bool(
                        container_position_safe
                        and position_error
                        <= float(
                            os.environ.get(
                                "ROUNDTRIP_CONTAINER_IK_MAX_POSITION_ERROR_M", "0.10"
                            )
                        )
                        and np.isfinite(rotation_error)
                    )
                else:
                    accepted = bool(
                        position_error
                        <= float(
                            os.environ.get(
                                "ROUNDTRIP_SEQUENTIAL_IK_MAX_POSITION_ERROR_M",
                                "0.06",
                            )
                        )
                        and rotation_error
                        <= float(
                            os.environ.get(
                                "ROUNDTRIP_SEQUENTIAL_IK_MAX_ROTATION_ERROR_DEG",
                                "12.0",
                            )
                        )
                    )
                score = (
                    position_error / 0.020
                    + (0.40 * joint_delta if container_drop else rotation_error / 5.0 + 0.12 * joint_delta)
                    + 0.002 * candidate_index
                )
                diagnostics.append(
                    {
                        "candidate_index": candidate_index,
                        "live_root_position": live_root_position.tolist(),
                        "planned_root_position": planned_root_position.tolist(),
                        "live_root_yaw_deg": float(np.degrees(live_root_yaw)),
                        "target_gripper_position": np.asarray(
                            gripper_position, dtype=np.float64
                        ).tolist(),
                        "solved_site_position": solved_site_position.tolist(),
                        "predicted_object_position": (
                            None
                            if predicted_object_position is None
                            else predicted_object_position.tolist()
                        ),
                        "predicted_object_quaternion_wxyz": (
                            None
                            if predicted_object_quaternion_wxyz is None
                            else predicted_object_quaternion_wxyz.tolist()
                        ),
                        "predicted_object_aabb_half_size": (
                            None
                            if predicted_object_aabb_half_size is None
                            else predicted_object_aabb_half_size.tolist()
                        ),
                        "container_position_safe": container_position_safe,
                        "position_error_m": position_error,
                        "rotation_error_deg": rotation_error,
                        "joint_delta_l2": joint_delta,
                        "accepted": accepted,
                        "score": score,
                        **candidate,
                    }
                )
                if accepted and (best is None or score < float(best["score"])):
                    best = {
                        "score": score,
                        "candidate": candidate,
                        "ik_result": ik_result,
                        "gripper_position": gripper_position,
                        "gripper_quaternion_wxyz": gripper_quaternion_wxyz,
                    }
                    early_accept_score = float(
                        os.environ.get(
                            "ROUNDTRIP_SEQUENTIAL_EARLY_ACCEPT_SCORE", "-1.0"
                        )
                    )
                    if early_accept_score >= 0.0 and score <= early_accept_score:
                        break
            if best is None:
                logger.warning(
                    "Sequential {}-hand tabletop placement rejected all {}/{} "
                    "fixed-root IK candidates from the achieved root: {}",
                    gripper_side,
                    len(diagnostics),
                    len(candidates),
                    json.dumps(diagnostics, separators=(",", ":")),
                )
                raise ValueError(
                    "no physical placement target is reachable from the achieved root"
                )

            selected = best["candidate"]
            ik_result = best["ik_result"]
            ik_result.update(
                {
                    "root_position": planned_root_position.tolist(),
                    "root_quaternion_xyzw": live_root_quaternion_xyzw.tolist(),
                    "root_yaw_rad": live_root_yaw,
                    "target_gripper_center_position": best[
                        "gripper_position"
                    ].tolist(),
                    "target_gripper_center_quaternion_wxyz": best[
                        "gripper_quaternion_wxyz"
                    ].tolist(),
                    "authored_object_orientation_bias_deg": (
                        reference_orientation_bias_deg.tolist()
                    ),
                    "authored_reference_object_quaternion_wxyz": (
                        reference_object_quaternion_wxyz
                    ),
                    "roundtrip_sequential_tabletop_search": {
                        "selected": selected,
                        "score": float(best["score"]),
                        "candidate_diagnostics": diagnostics,
                        "evaluated_candidate_count": len(diagnostics),
                        "available_candidate_count": len(candidates),
                        "navigation_completed_before_search": True,
                        "live_root_fixed": abs(reference_root_advance_m) <= 1e-9,
                        "authored_root_advance_m": reference_root_advance_m,
                        "simulation_state_modified": False,
                        "container_checkpoint_transform_remeasured": container_drop,
                        "live_gripper_position": (
                            None
                            if live_gripper_position is None
                            else live_gripper_position.tolist()
                        ),
                        "live_gripper_quaternion_wxyz": (
                            None
                            if live_gripper_quaternion_wxyz is None
                            else live_gripper_quaternion_wxyz.tolist()
                        ),
                    },
                }
            )
            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            seed_path = output_dir / f"roundtrip_{leg}_live_place_seed.pkl"
            motion_path = output_dir / f"roundtrip_{leg}_live_place_motion.pkl"
            ik_path = output_dir / f"roundtrip_{leg}_live_place_ik.json"
            policy_dof_name_set = {str(item) for item in self.dof_names}
            extra_dof_by_name = {
                name: live_dof_by_name[name]
                for name in VLA_PICKER_DOF_NAMES
                if name not in policy_dof_name_set
            }
            preserve_source_lower_body_reference = config_bool(
                os.environ.get(
                    "ROUNDTRIP_SEQUENTIAL_PLACE_PRESERVE_SOURCE_LOWER_BODY_REFERENCE",
                    "false",
                )
            )
            seed_summary = build_live_state_motion_seed(
                state["place_motion_file"],
                seed_path,
                root_position=live_root_position,
                root_quaternion_xyzw=live_root_quaternion_xyzw,
                policy_dof=np.asarray(self.q, dtype=np.float64),
                extra_dof_by_name=extra_dof_by_name,
                policy_dof_names=[str(name) for name in self.dof_names],
                preserve_source_policy_dof_names=(
                    G1_LOWER_BODY_JOINTS
                    if preserve_source_lower_body_reference
                    else ()
                ),
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
            )
            ik_path.write_text(json.dumps(ik_result, indent=2) + "\n", encoding="utf-8")
            # The sequential place motion already ends at a closed-loop gated
            # hover pose.  A long generic terminal hold keeps squeezing the
            # bottle after the arm has arrived and, in pure contact transport,
            # gives it time to creep out before the release state can run.
            # Keep one second for the 1.5 s policy horizon to settle, then let
            # the measured pose/facing gates below decide when opening is safe.
            sequential_hold_frames = max(
                1,
                int(
                    os.environ.get(
                        "ROUNDTRIP_SEQUENTIAL_PLACE_IK_HOLD_FRAMES", "30"
                    )
                ),
            )
            sequential_interp_frames = int(
                os.environ.get("ROUNDTRIP_SEQUENTIAL_PLACE_IK_FRAMES", "120")
            )
            append_summary = append_grasp_ik_motion_segment(
                seed_path,
                ik_result,
                output_path=motion_path,
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
                interp_frames=sequential_interp_frames,
                hold_frames=sequential_hold_frames,
                refine_at_fixed_root=False,
            )
            if abs(reference_root_advance_m) > 1e-9:
                # ``ik_result.root_position`` is already the advanced endpoint;
                # append_grasp_ik_motion_segment interpolates the seed root to
                # it. Applying a second planar postprocess here doubled the
                # requested displacement and made the tracked reference
                # physically inconsistent with its arm solve.
                append_summary["planar_root_reference_advance"] = {
                    "requested_advance_m": reference_root_advance_m,
                    "application": "ik_endpoint_root_interpolation",
                    "applied_once": True,
                }
            place_result = state.get("place_result")
            if not isinstance(place_result, dict):
                place_result = {}
                state["place_result"] = place_result
            place_result["post_walk_ik_append"] = append_summary
            place_result["live_place_seed"] = seed_summary
            place_result["sequential_tabletop_search"] = diagnostics
            state["roundtrip_place_ik_result_path"] = str(ik_path)
            state["roundtrip_sequential_selected_target"] = {
                "object_world_position": selected["support_object_position"],
                "hover_object_position": selected["hover_object_position"],
                "object_quaternion_wxyz": reference_object_quaternion_wxyz,
                "authored_reference_object_quaternion_wxyz": (
                    reference_object_quaternion_wxyz
                ),
                "authored_object_orientation_bias_deg": (
                    reference_orientation_bias_deg.tolist()
                ),
            }
            state["roundtrip_place_current_gripper_target"] = {
                "position": best["gripper_position"].tolist(),
                "quaternion_wxyz": best["gripper_quaternion_wxyz"].tolist(),
                # The initial motion intentionally approaches a hover pose,
                # but every pre-release correction must converge to physical
                # tabletop support.  Keeping the hover center here makes the
                # vertical release gate detect a 2 cm error while the
                # correction solver commands almost no downward motion.
                "object_position": selected["support_object_position"],
                "object_quaternion_wxyz": reference_object_quaternion_wxyz,
            }
            state["roundtrip_sequential_local_root_position"] = (
                live_root_position.tolist()
            )
            state["roundtrip_sequential_local_root_yaw_rad"] = live_root_yaw
            state["place_motion_file"] = str(motion_path)
            state["roundtrip_sequential_local_place_started"] = True
            self.replace_active_motion(motion_path)
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            if "ref_motion_phase" in self.history_handler.history.keys():
                self.history_handler.history["ref_motion_phase"] *= 0
            logger.info(
                "Started sequential {} local placement after navigation: root={} "
                "yaw={:.2f}deg, support_point={}, root_advance_m={:.3f}, score={:.4f}, "
                "terminal_hold_frames={}, reference_root_advance_m={:.3f}, "
                "reference_object_orientation_bias_deg={}.",
                leg,
                np.round(live_root_position, 4).tolist(),
                float(np.degrees(live_root_yaw)),
                np.round(selected["support_object_position"], 4).tolist(),
                reference_root_advance_m,
                float(best["score"]),
                sequential_hold_frames,
                reference_root_advance_m,
                np.round(reference_orientation_bias_deg, 3).tolist(),
            )
            return True
        except Exception as exc:
            logger.exception("Could not start sequential local table placement: {}", exc)
            return False

    def _start_pick_place_pre_release_palm_replan(
        self,
        state: dict[str, Any],
        place_target: dict[str, Any],
        *,
        failure_reason: str,
    ) -> bool:
        """Compensate fixed-root place-hand bias without advancing MuJoCo."""

        if config_bool(state.get("phase_keypoint_runtime_enabled", False)) or config_bool(
            os.environ.get("G1_INTERACTIVE_BINDING_COMPENSATION_ONLY", False)
        ):
            logger.warning(
                "Rejected legacy pre-release palm compensation: no interactive "
                "IK phase binding authorized this replan path."
            )
            return False

        if not config_bool(
            os.environ.get("PICK_PLACE_PRE_RELEASE_PALM_REPLAN_ENABLED", False)
        ):
            return False
        attempt = int(state.get("place_palm_replan_count", 0)) + 1
        max_attempts = max(
            0,
            int(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_MAX_ATTEMPTS", "1"
                )
            ),
        )
        if attempt > max_attempts:
            return False
        state["place_palm_replan_count"] = attempt
        sim_time_before = float(self.data.time)
        wall_start = time.monotonic()
        try:
            from scripts.append_grasp_ik_motion_segment import (
                append_grasp_ik_motion_segment,
            )
            from scripts.solve_grasp_root_ik_g1 import (
                VLA_PICKER_DOF_NAMES,
                refine_grasp_ik_at_fixed_root,
            )

            motion_path = self._resolve_runtime_path(state["place_motion_file"])
            bundle = joblib.load(motion_path)
            motion = bundle.get("constrained_motion")
            if not isinstance(motion, dict):
                raise ValueError("active place motion has no constrained_motion")
            policy_names = [str(name) for name in self.dof_names]
            policy_q = np.asarray(motion["dof"][-1], dtype=np.float64)
            extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
            extra_q = np.asarray(motion.get("extra_dof")[-1], dtype=np.float64)
            dof_by_name = dict(zip(policy_names, policy_q, strict=True))
            dof_by_name.update(dict(zip(extra_names, extra_q, strict=True)))
            missing = [name for name in VLA_PICKER_DOF_NAMES if name not in dof_by_name]
            if missing:
                raise ValueError(f"place palm replan is missing joints: {missing}")
            terminal_dof = np.asarray(
                [dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                dtype=np.float64,
            )
            root_position = np.asarray(
                motion["root_trans_offset"][-1], dtype=np.float64
            )
            root_quaternion_xyzw = np.asarray(
                motion["root_rot"][-1], dtype=np.float64
            )
            root_quaternion_xyzw /= max(
                np.linalg.norm(root_quaternion_xyzw), 1.0e-12
            )
            root_yaw = float(
                sRot.from_quat(root_quaternion_xyzw).as_euler("xyz")[2]
            )
            target_position = (
                self._get_pick_place_pre_release_palm_target_position(
                    state, place_target
                )
            )
            if target_position is None:
                raise ValueError("place palm target position is unavailable")
            target_position = np.asarray(target_position, dtype=np.float64)
            site_name = str(state.get("current_site_name", "right_gripper_center"))
            site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, site_name
            )
            if site_id < 0:
                raise ValueError(f"place palm site {site_name!r} is unavailable")
            # Evaluate the terminal pose of the motion that is being refined in
            # a separate MuJoCo data object.  Every retry must add its measured
            # Cartesian correction to this *current reference*, not restart
            # from the original task-space target.
            reference_probe = mujoco.MjData(self.model)
            reference_probe.qpos[:] = self.model.qpos0
            reference_probe.qvel[:] = 0.0
            reference_probe.qpos[0:3] = root_position
            reference_probe.qpos[3:7] = root_quaternion_xyzw[[3, 0, 1, 2]]
            for joint_name, joint_value in zip(
                VLA_PICKER_DOF_NAMES, terminal_dof, strict=True
            ):
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                )
                if joint_id < 0:
                    raise ValueError(
                        f"place palm reference is missing joint {joint_name!r}"
                    )
                reference_probe.qpos[int(self.model.jnt_qposadr[joint_id])] = (
                    float(joint_value)
                )
            mujoco.mj_forward(self.model, reference_probe)
            current_reference_position = np.asarray(
                reference_probe.site_xpos[site_id], dtype=np.float64
            ).copy()
            # This is a position-bias correction after the palm-down IK has
            # already been tracked.  Preserve the measured palm-down frame so
            # a retry cannot introduce an unrelated wrist twist from the
            # container object's orientation metadata.
            target_site_xyzw = sRot.from_matrix(
                np.asarray(
                    self.data.site_xmat[site_id], dtype=np.float64
                ).reshape(3, 3)
            ).as_quat()
            target_quaternion_wxyz = target_site_xyzw[[3, 0, 1, 2]]
            actual_position = np.asarray(
                self.data.site_xpos[site_id], dtype=np.float64
            ).copy()
            measured_error = target_position - actual_position
            footprint_result = self._pick_place_pre_release_containment_xy_result(
                state, place_target
            )
            geometry_compensation = np.zeros(3, dtype=np.float64)
            if isinstance(footprint_result, dict):
                footprint_fits_xy = np.asarray(
                    footprint_result.get("footprint_fits_xy", [True, True]),
                    dtype=bool,
                )
                if footprint_fits_xy.shape != (2,) or not np.all(
                    footprint_fits_xy
                ):
                    raise RuntimeError(
                        "held-object footprint cannot fit inside the configured "
                        f"opening: {footprint_result}"
                    )
                recommended_xy = np.asarray(
                    footprint_result.get("recommended_xy_correction_m", [0.0, 0.0]),
                    dtype=np.float64,
                )
                if recommended_xy.shape != (2,) or not np.isfinite(
                    recommended_xy
                ).all():
                    raise RuntimeError(
                        "held-object footprint returned an invalid XY correction"
                    )
                geometry_compensation[:2] = recommended_xy
            max_palm_target_error_m = max(
                0.0,
                float(
                    os.environ.get(
                        "PICK_PLACE_PRE_RELEASE_MAX_PALM_TARGET_ERROR_M",
                        "0.055",
                    )
                ),
            )
            palm_replan_fraction = float(
                np.clip(
                    float(
                        os.environ.get(
                            "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_TARGET_FRACTION",
                            "0.90",
                        )
                    ),
                    0.0,
                    1.0,
                )
            )
            palm_replan_limit_m = (
                palm_replan_fraction * max_palm_target_error_m
            )
            predicted_position = actual_position + geometry_compensation
            residual_palm_error = target_position - predicted_position
            residual_palm_error_norm = float(np.linalg.norm(residual_palm_error))
            palm_gate_compensation = np.zeros(3, dtype=np.float64)
            footprint_gate_enabled = config_bool(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_CONTAINMENT_XY_GATE_ENABLED",
                    False,
                )
            )
            palm_required_with_containment = config_bool(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_PALM_TARGET_REQUIRED_WITH_CONTAINMENT",
                    True,
                )
            )
            # Match the physical release gate: when containment owns success
            # and the palm target is explicitly advisory, do not mix its
            # potentially opposing correction into the footprint correction.
            # The next physical sample decides whether another frozen-time
            # current-reference replan is needed.
            palm_gate_required = bool(
                not footprint_gate_enabled or palm_required_with_containment
            )
            if (
                palm_gate_required
                and residual_palm_error_norm > palm_replan_limit_m
            ):
                palm_gate_compensation = residual_palm_error * (
                    (residual_palm_error_norm - palm_replan_limit_m)
                    / max(residual_palm_error_norm, 1.0e-12)
                )
            gain = float(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_BIAS_GAIN", "1.0"
                )
            )
            # Move only as far as required to put the complete held-object
            # footprint over the opening and to bring the palm inside its
            # acceptance ball.  Compensating the full fixed-root palm bias can
            # shear or rotate an already-secure physical grasp.
            compensation = gain * (
                geometry_compensation + palm_gate_compensation
            )
            max_compensation = max(
                0.0,
                float(
                    os.environ.get(
                        "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_MAX_COMPENSATION_M",
                        "0.15",
                    )
                ),
            )
            compensation_norm = float(np.linalg.norm(compensation))
            if max_compensation > 0.0 and compensation_norm > max_compensation:
                compensation *= max_compensation / compensation_norm
            compensated_target = current_reference_position + compensation
            ik_result = refine_grasp_ik_at_fixed_root(
                root_position=root_position,
                root_yaw_rad=root_yaw,
                root_quaternion_xyzw=root_quaternion_xyzw,
                base_dof=terminal_dof,
                target_site_position=compensated_target,
                target_quaternion_wxyz=quat_normalize_wxyz(
                    target_quaternion_wxyz
                ),
                target_site_name=site_name,
                gripper_side=str(state.get("gripper_side", "right")),
                max_waist_roll_rad=0.005,
                max_waist_pitch_rad=0.45,
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                lock_waist_to_base=True,
            )
            max_ik_error = float(
                os.environ.get(
                    "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_MAX_IK_ERROR_M", "0.025"
                )
            )
            if float(ik_result["position_error_m"]) > max_ik_error:
                raise RuntimeError(
                    "place palm compensation IK missed gate: "
                    f"{float(ik_result['position_error_m']):.4f}m > "
                    f"{max_ik_error:.4f}m"
                )
            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            output_motion = output_dir / f"pre_release_palm_replan_{attempt:02d}.pkl"
            output_summary = output_dir / f"pre_release_palm_replan_{attempt:02d}.json"
            append_summary = append_grasp_ik_motion_segment(
                motion_path,
                ik_result,
                output_path=output_motion,
                mjcf_path=(
                    "humanoidverse/data/robots/g1/"
                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                ),
                interp_frames=max(
                    1,
                    int(
                        os.environ.get(
                            "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_FRAMES", "120"
                        )
                    ),
                ),
                hold_frames=max(
                    1,
                    int(
                        os.environ.get(
                            "PICK_PLACE_PRE_RELEASE_PALM_REPLAN_HOLD_FRAMES", "50"
                        )
                    ),
                ),
                refine_at_fixed_root=False,
                retain_last_frame_only=True,
            )
            sim_time_after = float(self.data.time)
            if abs(sim_time_after - sim_time_before) > 1.0e-12:
                raise RuntimeError(
                    "MuJoCo time advanced during place palm replan: "
                    f"{sim_time_before:.9f} -> {sim_time_after:.9f}"
                )
            summary = {
                "status": "ready",
                "attempt": attempt,
                "trigger": failure_reason,
                "simulation_time_before_s": sim_time_before,
                "simulation_time_after_s": sim_time_after,
                "simulation_time_advanced_s": sim_time_after - sim_time_before,
                "wall_planning_time_s": time.monotonic() - wall_start,
                "actual_palm_position": actual_position.tolist(),
                "current_reference_palm_position": (
                    current_reference_position.tolist()
                ),
                "physical_target_position": target_position.tolist(),
                "target_orientation_source": "measured_palm_down_site",
                "target_minus_actual_error_m": measured_error.tolist(),
                "pre_replan_footprint": footprint_result,
                "geometry_minimum_compensation_m": geometry_compensation.tolist(),
                "palm_gate_minimum_compensation_m": palm_gate_compensation.tolist(),
                "palm_replan_limit_m": palm_replan_limit_m,
                "bias_gain": gain,
                "applied_reference_compensation_m": compensation.tolist(),
                "compensated_reference_target": compensated_target.tolist(),
                "preserved_reference_root_position": root_position.tolist(),
                "preserved_reference_root_yaw_rad": root_yaw,
                "ik": ik_result,
                "append": append_summary,
                "motion_file": str(output_motion),
            }
            output_summary.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            state["place_palm_replan_summary"] = summary
            state["place_motion_file"] = str(output_motion)
            state["pre_release_palm_gate_start_timer"] = None
            state["pre_release_palm_gate_last_timer"] = None
            state["pre_release_palm_gate_stable_steps"] = 0
            state["pre_release_palm_gate_pass_logged"] = False
            self.replace_active_motion(output_motion)
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            logger.warning(
                "Place palm compensation {} ready after {:.3f}s wall time; "
                "MuJoCo remained frozen at {:.6f}s. Tracking {} before release.",
                attempt,
                float(summary["wall_planning_time_s"]),
                sim_time_after,
                output_motion,
            )
            return True
        except Exception as exc:
            logger.exception(
                "Place palm compensation {} failed with MuJoCo time delta {:.9f}s: {}",
                attempt,
                float(self.data.time) - sim_time_before,
                exc,
            )
            return False

    def _apply_roundtrip_place_correction(
        self,
        state: dict[str, Any],
        placement_result: dict[str, Any],
    ) -> bool:
        """Correct the hand target while keeping the table-facing body fixed."""

        live_pose = self._get_pick_place_live_object_pose(state["pick_object_target_name"])
        current_target = state.get("roundtrip_place_current_gripper_target")
        if live_pose is None or not isinstance(current_target, dict):
            return False
        try:
            desired_object_position = np.asarray(current_target["object_position"], dtype=np.float64)
            desired_object_quaternion = np.asarray(
                current_target["object_quaternion_wxyz"], dtype=np.float64
            )
            current_gripper_position = np.asarray(current_target["position"], dtype=np.float64)
            current_gripper_quaternion = np.asarray(
                current_target["quaternion_wxyz"], dtype=np.float64
            )
            position_correction = desired_object_position - live_pose["position"]
            position_correction *= float(
                state.get(
                    "roundtrip_place_correction_gain",
                    os.environ.get("ROUNDTRIP_PLACE_CORRECTION_GAIN", 0.65),
                )
            )
            # Correct only axes that actually failed their pre-release gate.
            # A bottle can already be safely inside the tabletop footprint
            # while still hovering too high; recentering XY in that state
            # creates a large, unnecessary shear load on the closed fingers.
            # The physical placement evaluator remains authoritative for the
            # gate values, so this deadband does not weaken acceptance.
            if float(placement_result.get("xy_error_m", float("inf"))) <= float(
                state.get("roundtrip_pre_release_max_xy_error_m", 0.12)
            ):
                position_correction[:2] = 0.0
            if float(
                placement_result.get("vertical_error_m", float("inf"))
            ) <= float(
                state.get("roundtrip_pre_release_max_vertical_error_m", 0.10)
            ):
                position_correction[2] = 0.0
            position_correction[:2] = np.clip(position_correction[:2], -0.12, 0.12)
            position_correction[2] = float(np.clip(position_correction[2], -0.02, 0.02))
            corrected_gripper_position = current_gripper_position + position_correction
            corrected_gripper_quaternion = current_gripper_quaternion.copy()
            rotation_correction_deg = 0.0
            upright_error_deg = float(
                placement_result.get("upright_error_deg", float("inf"))
            )
            if upright_error_deg > float(
                state.get("roundtrip_pre_release_max_upright_error_deg", 20.0)
            ):
                live_object_rotation = sRot.from_quat(
                    np.asarray(live_pose["quaternion_wxyz"], dtype=np.float64)[
                        [1, 2, 3, 0]
                    ]
                )
                object_up_world = live_object_rotation.apply(
                    np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
                )
                upright_world = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
                correction_axis = np.cross(object_up_world, upright_world)
                correction_sine = float(np.linalg.norm(correction_axis))
                correction_cosine = float(
                    np.clip(np.dot(object_up_world, upright_world), -1.0, 1.0)
                )
                if correction_sine > 1.0e-8:
                    correction_axis /= correction_sine
                    full_correction_rad = float(
                        np.arctan2(correction_sine, correction_cosine)
                    )
                    correction_gain = float(
                        os.environ.get(
                            "ROUNDTRIP_PLACE_ROTATION_CORRECTION_GAIN", "0.5"
                        )
                    )
                    max_correction_rad = float(
                        np.deg2rad(
                            float(
                                os.environ.get(
                                    "ROUNDTRIP_PLACE_MAX_ROTATION_CORRECTION_DEG",
                                    "8.0",
                                )
                            )
                        )
                    )
                    applied_correction_rad = min(
                        max_correction_rad,
                        max(0.0, correction_gain) * full_correction_rad,
                    )
                    gripper_rotation = sRot.from_quat(
                        current_gripper_quaternion[[1, 2, 3, 0]]
                    )
                    corrected_rotation = (
                        sRot.from_rotvec(
                            correction_axis * applied_correction_rad
                        )
                        * gripper_rotation
                    )
                    corrected_xyzw = corrected_rotation.as_quat()
                    corrected_gripper_quaternion = corrected_xyzw[
                        [3, 0, 1, 2]
                    ]
                    rotation_correction_deg = float(
                        np.degrees(applied_correction_rad)
                    )
            from scripts.append_grasp_ik_motion_segment import append_grasp_ik_motion_segment
            from scripts.solve_grasp_root_ik_g1 import (
                VLA_PICKER_DOF_NAMES,
                refine_grasp_ik_at_fixed_root,
            )

            previous_ik_path = self._resolve_runtime_path(state["roundtrip_place_ik_result_path"])
            previous_ik = json.loads(previous_ik_path.read_text(encoding="utf-8"))
            current_motion_path = self._resolve_runtime_path(state["place_motion_file"])
            current_bundle = joblib.load(current_motion_path)
            if not isinstance(current_bundle, dict) or not current_bundle:
                raise ValueError(
                    f"invalid round-trip place correction motion: {current_motion_path}"
                )
            current_motion = current_bundle.get("constrained_motion")
            if current_motion is None:
                current_motion = next(iter(current_bundle.values()))
            policy_dof = np.asarray(current_motion["dof"], dtype=np.float64)
            extra_dof = np.asarray(current_motion.get("extra_dof"), dtype=np.float64)
            extra_dof_names = [
                str(name) for name in current_motion.get("extra_dof_names", [])
            ]
            policy_dof_names = [str(name) for name in self.dof_names]
            if (
                policy_dof.ndim != 2
                or policy_dof.shape[1] != len(policy_dof_names)
                or extra_dof.ndim != 2
                or extra_dof.shape[1] != len(extra_dof_names)
            ):
                raise ValueError(
                    "round-trip place correction motion has incompatible DOFs: "
                    f"policy={policy_dof.shape}/{len(policy_dof_names)}, "
                    f"extra={extra_dof.shape}/{len(extra_dof_names)}"
                )
            terminal_dof_by_name = {
                name: float(value)
                for name, value in zip(policy_dof_names, policy_dof[-1])
            }
            terminal_dof_by_name.update(
                {
                    name: float(value)
                    for name, value in zip(extra_dof_names, extra_dof[-1])
                }
            )
            missing_dof_names = [
                name for name in VLA_PICKER_DOF_NAMES if name not in terminal_dof_by_name
            ]
            if missing_dof_names:
                raise ValueError(
                    "round-trip place correction motion is missing joints: "
                    f"{missing_dof_names}"
                )
            terminal_full_dof = np.asarray(
                [terminal_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                dtype=np.float64,
            )
            root_position = np.asarray(
                current_motion["root_trans_offset"][-1], dtype=np.float64
            )
            root_quaternion_xyzw = np.asarray(
                current_motion["root_rot"][-1], dtype=np.float64
            )
            root_quaternion_xyzw /= np.linalg.norm(root_quaternion_xyzw)
            root_yaw = float(
                sRot.from_quat(root_quaternion_xyzw)
                .as_euler("xyz", degrees=False)[2]
            )
            ik_result = refine_grasp_ik_at_fixed_root(
                root_position=root_position,
                root_yaw_rad=root_yaw,
                root_quaternion_xyzw=root_quaternion_xyzw,
                base_dof=terminal_full_dof,
                target_site_position=corrected_gripper_position,
                target_quaternion_wxyz=corrected_gripper_quaternion,
                target_site_name=str(
                    previous_ik.get("site_name", "right_gripper_center")
                ),
                gripper_side=str(previous_ik.get("gripper_side", "right")),
                max_waist_roll_rad=float(
                    previous_ik.get("max_waist_roll_rad", 0.005)
                ),
                max_waist_pitch_rad=float(
                    previous_ik.get("max_waist_pitch_rad", 0.45)
                ),
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                lock_waist_to_base=True,
            )
            ik_result.update(
                {
                    "target_gripper_center_position": (
                        corrected_gripper_position.tolist()
                    ),
                    "target_gripper_center_quaternion_wxyz": (
                        corrected_gripper_quaternion.tolist()
                    ),
                    "roundtrip_fixed_root_arm_correction": {
                        "applied": True,
                        "position_correction": position_correction.tolist(),
                        "root_translation_locked": True,
                        "root_rotation_locked": True,
                        "waist_locked": True,
                    },
                }
            )
            correction_index = int(state.get("roundtrip_place_correction_count", 0)) + 1
            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            leg = str(state.get("roundtrip_leg", "outbound"))
            ik_path = output_dir / f"roundtrip_{leg}_place_correction_{correction_index:02d}_ik.json"
            motion_path = output_dir / f"roundtrip_{leg}_place_correction_{correction_index:02d}.pkl"
            ik_path.write_text(json.dumps(ik_result, indent=2) + "\n", encoding="utf-8")
            state["roundtrip_place_ik_result_path"] = str(ik_path)
            append_summary = append_grasp_ik_motion_segment(
                state["place_motion_file"],
                ik_result,
                output_path=motion_path,
                mjcf_path="humanoidverse/data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml",
                interp_frames=int(state.get("roundtrip_place_correction_frames", 120)),
                hold_frames=int(state.get("roundtrip_place_correction_hold_frames", 45)),
                refine_at_fixed_root=False,
                retain_last_frame_only=True,
            )
            state["roundtrip_place_correction_count"] = correction_index
            state["roundtrip_place_final_hold_start_step"] = None
            state["roundtrip_pre_release_facing_hold_start_timer"] = None
            state["roundtrip_pre_release_facing_stable_steps"] = 0
            state["roundtrip_pre_release_facing_last_evaluated_timer"] = None
            state["roundtrip_pre_release_facing_pass_logged"] = False
            state["roundtrip_pre_release_object_stable_start_step"] = None
            state["roundtrip_pre_release_object_last_timer"] = None
            state["roundtrip_pre_release_object_last_log_timer"] = None
            state["roundtrip_pre_release_object_stable_steps"] = 0
            state["roundtrip_place_current_gripper_target"] = {
                "position": corrected_gripper_position.tolist(),
                "quaternion_wxyz": corrected_gripper_quaternion.tolist(),
                "object_position": desired_object_position.tolist(),
                "object_quaternion_wxyz": desired_object_quaternion.tolist(),
            }
            state["place_motion_file"] = str(motion_path)
            self.replace_active_motion(motion_path)
            self._force_stand_reference = False
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            logger.info(
                "Started round-trip {} pre-release correction {}: live_error={}, "
                "hand_reference_shift={}, hand_rotation_shift={:.2f}deg, "
                "fixed_root=True, append={}",
                leg,
                correction_index,
                placement_result.get("reason"),
                np.round(position_correction, 5).tolist(),
                rotation_correction_deg,
                append_summary,
            )
            return True
        except Exception as exc:
            logger.exception("Could not build round-trip pre-release correction: {}", exc)
            return False

    def _build_roundtrip_direct_left_pick_motion(
        self,
        state: dict[str, Any],
        left_pick_ik: dict[str, Any],
        output_dir: Path,
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        """Reach for the live bottle from the post-place pose without locomotion."""

        recovery_motion_value = state.get("roundtrip_post_place_reverse_motion_file")
        if not recovery_motion_value:
            raise ValueError(
                "direct round-trip left pick requires the post-place recovery motion"
            )
        recovery_motion_path = self._resolve_runtime_path(recovery_motion_value)
        recovery_bundle = joblib.load(recovery_motion_path)
        recovery_motion = recovery_bundle.get("constrained_motion")
        if not isinstance(recovery_motion, dict):
            if len(recovery_bundle) != 1:
                raise KeyError(
                    "round-trip recovery motion has no unambiguous motion entry"
                )
            recovery_motion = next(iter(recovery_bundle.values()))

        recovery_root = np.asarray(
            recovery_motion["root_trans_offset"], dtype=np.float64
        )
        recovery_root_rot = np.asarray(
            recovery_motion["root_rot"], dtype=np.float64
        )
        recovery_dof = np.asarray(recovery_motion["dof"], dtype=np.float64)
        recovery_extra_dof = np.asarray(
            recovery_motion.get(
                "extra_dof", np.empty((len(recovery_dof), 0), dtype=np.float64)
            ),
            dtype=np.float64,
        )
        recovery_extra_names = [
            str(name) for name in recovery_motion.get("extra_dof_names", [])
        ]
        if recovery_root.shape != (len(recovery_dof), 3):
            raise ValueError(
                "post-place recovery root/DOF frame mismatch: "
                f"root={recovery_root.shape}, dof={recovery_dof.shape}"
            )
        if recovery_root_rot.shape != (len(recovery_dof), 4):
            raise ValueError(
                "post-place recovery root rotation/DOF frame mismatch: "
                f"root_rot={recovery_root_rot.shape}, dof={recovery_dof.shape}"
            )
        if recovery_extra_dof.shape != (
            len(recovery_dof),
            len(recovery_extra_names),
        ):
            raise ValueError(
                "post-place recovery extra DOF values/names do not match: "
                f"values={recovery_extra_dof.shape}, names={len(recovery_extra_names)}"
            )

        repo_root = REPO_ROOT
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from scripts.append_grasp_ik_motion_segment import (
            append_grasp_ik_motion_segment,
        )
        from scripts.retarget_npz_to_motionlib_pkl import parse_motion_mjcf
        from scripts.solve_grasp_root_ik_g1 import (
            VLA_PICKER_DOF_NAMES,
            refine_grasp_ik_at_fixed_root as refine_g1_grasp_ik_at_fixed_root,
        )

        motion_mjcf = repo_root / (
            "humanoidverse/data/robots/g1/"
            "g1_23dof_lock_wrist_fitmotionONLY.xml"
        )
        _, _, _, recovery_dof_names = parse_motion_mjcf(motion_mjcf)
        recovery_dof_names = [str(name) for name in recovery_dof_names]
        if recovery_dof.shape[1] != len(recovery_dof_names):
            raise ValueError(
                "post-place recovery DOF width does not match motion MJCF: "
                f"dof={recovery_dof.shape}, names={len(recovery_dof_names)}"
            )
        terminal_dof_by_name = {
            name: float(value)
            for name, value in zip(recovery_dof_names, recovery_dof[-1], strict=True)
        }
        terminal_dof_by_name.update(
            {
                name: float(value)
                for name, value in zip(
                    recovery_extra_names, recovery_extra_dof[-1], strict=True
                )
            }
        )
        missing_names = [
            name for name in VLA_PICKER_DOF_NAMES if name not in terminal_dof_by_name
        ]
        if missing_names:
            raise ValueError(
                "post-place recovery is missing fixed-root IK joints: "
                f"{missing_names}"
            )
        terminal_full_dof = np.asarray(
            [terminal_dof_by_name[name] for name in VLA_PICKER_DOF_NAMES],
            dtype=np.float64,
        )

        terminal_root = recovery_root[-1].copy()
        terminal_root_quaternion_xyzw = recovery_root_rot[-1].copy()
        terminal_root_quaternion_xyzw /= max(
            float(np.linalg.norm(terminal_root_quaternion_xyzw)), 1e-12
        )
        terminal_yaw = float(
            sRot.from_quat(terminal_root_quaternion_xyzw).as_euler("xyz")[2]
        )
        left_pick_ik = copy.deepcopy(left_pick_ik)
        authored_center_quaternion_wxyz = left_pick_ik.get(
            "roundtrip_right_authored_grasp_center_quaternion_wxyz"
        )
        palm_right_quaternion_wxyz = (
            left_robot_right_palm_authored_roll_grasp_center_quaternion_wxyz(
                terminal_yaw,
                authored_center_quaternion_wxyz,
            )
            if authored_center_quaternion_wxyz is not None
            else left_robot_right_palm_grasp_center_quaternion_wxyz(terminal_yaw)
        )
        left_pick_ik["target_gripper_center_quaternion_wxyz"] = list(
            palm_right_quaternion_wxyz
        )
        live_grasp_target_position = left_pick_ik.get(
            "roundtrip_live_grasp_target_position"
        )
        if live_grasp_target_position is not None:
            left_pick_ik["roundtrip_live_grasp_target_quaternion_wxyz"] = list(
                palm_right_quaternion_wxyz
            )
            pregrasp_clearance_m = max(
                0.0,
                float(left_pick_ik.get("roundtrip_left_pregrasp_clearance_m", 0.0)),
            )
            left_pick_ik["target_gripper_center_position"] = (
                np.asarray(live_grasp_target_position, dtype=np.float64)
                + np.asarray(
                    rotate_vector_wxyz(
                        palm_right_quaternion_wxyz,
                        [0.0, 0.0, -pregrasp_clearance_m],
                    ),
                    dtype=np.float64,
                )
            ).tolist()
        direct_ik = refine_g1_grasp_ik_at_fixed_root(
            root_position=terminal_root,
            root_yaw_rad=terminal_yaw,
            root_quaternion_xyzw=terminal_root_quaternion_xyzw,
            base_dof=terminal_full_dof,
            target_site_position=left_pick_ik[
                "target_gripper_center_position"
            ],
            target_quaternion_wxyz=left_pick_ik[
                "target_gripper_center_quaternion_wxyz"
            ],
            target_site_name="left_gripper_center",
            gripper_side="left",
            max_waist_roll_rad=float(
                left_pick_ik.get(
                    "max_waist_roll_rad", state.get("ik_max_waist_roll_rad", 0.005)
                )
            ),
            max_waist_pitch_rad=float(
                left_pick_ik.get(
                    "max_waist_pitch_rad",
                    state.get("ik_max_waist_pitch_rad", 0.45),
                )
            ),
            ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
            lock_waist_to_base=True,
        )
        direct_ik["root_quaternion_xyzw"] = (
            terminal_root_quaternion_xyzw.tolist()
        )
        direct_ik["target_gripper_center_position"] = list(
            left_pick_ik["target_gripper_center_position"]
        )
        direct_ik["target_gripper_center_quaternion_wxyz"] = list(
            left_pick_ik["target_gripper_center_quaternion_wxyz"]
        )
        for key, value in left_pick_ik.items():
            if str(key).startswith("roundtrip_"):
                direct_ik[key] = copy.deepcopy(value)
        max_position_error_m = float(
            state.get("ik_grasp_max_position_error_m", 0.020)
        )
        max_rotation_error_deg = float(
            state.get("ik_grasp_max_rotation_error_deg", 5.0)
        )
        min_joint_margin_rad = float(
            state.get("ik_grasp_min_joint_margin_rad", 0.0)
        )
        def validate_fixed_root_ik(
            ik_result: dict[str, Any],
            *,
            label: str,
        ) -> None:
            if (
                float(ik_result.get("position_error_m", float("inf")))
                > max_position_error_m
                or float(ik_result.get("rotation_error_deg", float("inf")))
                > max_rotation_error_deg
                or float(
                    ik_result.get(
                        "min_controlled_joint_margin_rad", -float("inf")
                    )
                )
                < min_joint_margin_rad
            ):
                raise ValueError(
                    f"fixed-root left-hand {label} is unreachable from the "
                    "post-place pose: "
                    f"position_error={float(ik_result.get('position_error_m', float('inf'))):.4f}m, "
                    f"rotation_error={float(ik_result.get('rotation_error_deg', float('inf'))):.2f}deg, "
                    f"joint_margin={float(ik_result.get('min_controlled_joint_margin_rad', -float('inf'))):.4f}rad"
                )

        validate_fixed_root_ik(direct_ik, label="pregrasp")

        live_grasp_position = left_pick_ik.get(
            "roundtrip_live_grasp_target_position"
        )
        live_grasp_quaternion = left_pick_ik.get(
            "roundtrip_live_grasp_target_quaternion_wxyz"
        )
        terminal_grasp_ik = direct_ik
        has_terminal_insertion = (
            live_grasp_position is not None and live_grasp_quaternion is not None
        )
        if has_terminal_insertion:
            terminal_grasp_ik = refine_g1_grasp_ik_at_fixed_root(
                root_position=terminal_root,
                root_yaw_rad=terminal_yaw,
                root_quaternion_xyzw=terminal_root_quaternion_xyzw,
                base_dof=direct_ik["dof"],
                target_site_position=live_grasp_position,
                target_quaternion_wxyz=live_grasp_quaternion,
                target_site_name="left_gripper_center",
                gripper_side="left",
                max_waist_roll_rad=float(
                    left_pick_ik.get(
                        "max_waist_roll_rad",
                        state.get("ik_max_waist_roll_rad", 0.005),
                    )
                ),
                max_waist_pitch_rad=float(
                    left_pick_ik.get(
                        "max_waist_pitch_rad",
                        state.get("ik_max_waist_pitch_rad", 0.45),
                    )
                ),
                ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                lock_waist_to_base=True,
            )
            terminal_grasp_ik["root_quaternion_xyzw"] = (
                terminal_root_quaternion_xyzw.tolist()
            )
            terminal_grasp_ik["target_gripper_center_position"] = list(
                live_grasp_position
            )
            terminal_grasp_ik[
                "target_gripper_center_quaternion_wxyz"
            ] = list(live_grasp_quaternion)
            for key, value in left_pick_ik.items():
                if str(key).startswith("roundtrip_"):
                    terminal_grasp_ik[key] = copy.deepcopy(value)
            terminal_grasp_ik["roundtrip_direct_terminal_insertion"] = True
            validate_fixed_root_ik(terminal_grasp_ik, label="terminal grasp")

        output_dir.mkdir(parents=True, exist_ok=True)
        pregrasp_ik_path = (
            output_dir / "roundtrip_return_left_pick_fixed_root_pregrasp_ik.json"
        )
        direct_ik_path = output_dir / "roundtrip_return_left_pick_fixed_root_ik.json"
        direct_motion_path = output_dir / "roundtrip_return_left_pick_direct_ik.pkl"
        pregrasp_ik_path.write_text(
            json.dumps(direct_ik, indent=2) + "\n", encoding="utf-8"
        )
        direct_ik_path.write_text(
            json.dumps(terminal_grasp_ik, indent=2) + "\n", encoding="utf-8"
        )
        pregrasp_append_summary = append_grasp_ik_motion_segment(
            recovery_motion_path,
            direct_ik,
            output_path=direct_motion_path,
            mjcf_path=motion_mjcf,
            interp_frames=int(
                state.get("roundtrip_left_direct_ik_interpolation_frames", 90)
            ),
            hold_frames=(
                0
                if has_terminal_insertion
                else int(state.get("roundtrip_left_direct_terminal_hold_frames", 60))
            ),
            refine_at_fixed_root=False,
            retain_last_frame_only=True,
        )
        append_summary = pregrasp_append_summary
        terminal_append_summary = None
        if has_terminal_insertion:
            terminal_append_summary = append_grasp_ik_motion_segment(
                direct_motion_path,
                terminal_grasp_ik,
                output_path=direct_motion_path,
                mjcf_path=motion_mjcf,
                interp_frames=int(
                    state.get("roundtrip_left_direct_insertion_frames", 90)
                ),
                hold_frames=int(
                    state.get("roundtrip_left_direct_terminal_hold_frames", 60)
                ),
                refine_at_fixed_root=False,
            )
            append_summary = dict(terminal_append_summary)
            # Recovery must reverse the complete direct reach, not merely the
            # terminal insertion. Preserve the original one-frame boundary.
            append_summary["retained_generated_frames"] = int(
                pregrasp_append_summary["retained_generated_frames"]
            )
            append_summary["retained_last_frame_only"] = True
            append_summary["appended_interp_frames"] = int(
                pregrasp_append_summary["appended_interp_frames"]
            ) + int(terminal_append_summary["appended_interp_frames"])
        append_summary.update(
            {
                "direct_fixed_root_left_pick": True,
                "auto_route_used": False,
                "source_recovery_motion": str(recovery_motion_path),
                "fixed_root_ik_json": str(direct_ik_path),
                "fixed_root_pregrasp_ik_json": str(pregrasp_ik_path),
                "terminal_insertion_appended": bool(has_terminal_insertion),
                "pregrasp_append": pregrasp_append_summary,
                "terminal_insertion_append": terminal_append_summary,
            }
        )
        return direct_motion_path, terminal_grasp_ik, append_summary

    def _write_roundtrip_return_route_default_pose(
        self,
        state: dict[str, Any],
        place_result: dict[str, Any],
        output_dir: Path,
    ) -> Path:
        """Materialize the physically executed post-place default for Auto Route."""

        recovery_motion_value = state.get("roundtrip_post_place_reverse_motion_file")
        if not recovery_motion_value:
            raise ValueError("round-trip return is missing its post-place recovery motion")
        recovery_motion_path = self._resolve_runtime_path(recovery_motion_value)
        recovery_bundle = joblib.load(recovery_motion_path)
        recovery_motion = recovery_bundle.get("constrained_motion")
        if not isinstance(recovery_motion, dict):
            if len(recovery_bundle) != 1:
                raise KeyError(
                    "round-trip recovery motion has no unambiguous motion entry"
                )
            recovery_motion = next(iter(recovery_bundle.values()))
        recovery_dof = np.asarray(recovery_motion["dof"], dtype=np.float64)
        recovery_root_trans = np.asarray(
            recovery_motion["root_trans_offset"], dtype=np.float64
        )
        recovery_extra_dof = np.asarray(
            recovery_motion.get(
                "extra_dof", np.empty((len(recovery_dof), 0))
            ),
            dtype=np.float64,
        )
        recovery_extra_names = [
            str(name) for name in recovery_motion.get("extra_dof_names", [])
        ]
        if recovery_dof.ndim != 2:
            raise ValueError(
                f"invalid recovery DOF shape: {recovery_dof.shape}"
            )
        if recovery_root_trans.shape != (len(recovery_dof), 3):
            raise ValueError(
                "recovery root translation does not match its DOF frames: "
                f"root={recovery_root_trans.shape}, dof={recovery_dof.shape}"
            )
        if recovery_extra_dof.shape != (
            len(recovery_dof),
            len(recovery_extra_names),
        ):
            raise ValueError(
                "recovery extra DOF values/names do not match: "
                f"values={recovery_extra_dof.shape}, names={len(recovery_extra_names)}"
            )

        append_summary = place_result.get("post_walk_ik_append")
        if not isinstance(append_summary, dict):
            raise ValueError(
                "round-trip return requires the outbound place IK append summary"
            )
        retained_frames = int(append_summary.get("retained_generated_frames", 0))
        if retained_frames <= 0:
            raise ValueError(
                "outbound place result has no retained Auto Route frames"
            )
        source_motion_value = place_result.get("motion_file") or state.get(
            "place_motion_file"
        )
        if not source_motion_value:
            raise ValueError("outbound place result has no source motion")
        source_motion_path = self._resolve_runtime_path(source_motion_value)
        source_bundle = joblib.load(source_motion_path)
        source_motion = source_bundle.get("constrained_motion")
        if not isinstance(source_motion, dict):
            if len(source_bundle) != 1:
                raise KeyError(
                    "round-trip source motion has no unambiguous motion entry"
                )
            source_motion = next(iter(source_bundle.values()))
        source_dof = np.asarray(source_motion["dof"], dtype=np.float64)
        source_extra_dof = np.asarray(
            source_motion.get(
                "extra_dof", np.empty((len(source_dof), 0))
            ),
            dtype=np.float64,
        )
        source_extra_names = [
            str(name) for name in source_motion.get("extra_dof_names", [])
        ]
        source_frame = retained_frames - 1
        if not 0 <= source_frame < len(source_dof):
            raise ValueError(
                "outbound Auto Route source frame is outside its motion: "
                f"frame={source_frame}, frames={len(source_dof)}"
            )
        if source_extra_dof.shape != (len(source_dof), len(source_extra_names)):
            raise ValueError(
                "outbound source extra DOF values/names do not match: "
                f"values={source_extra_dof.shape}, names={len(source_extra_names)}"
            )
        source_npz_path = source_motion_path.with_suffix(".npz")
        if not source_npz_path.is_file():
            raise FileNotFoundError(
                "outbound Auto Route canonical NPZ is unavailable: "
                f"{source_npz_path}"
            )
        with np.load(source_npz_path, allow_pickle=False) as source_motion_npz:
            source_local_rot_mats = np.asarray(
                source_motion_npz["local_rot_mats"], dtype=np.float64
            )
        if source_local_rot_mats.ndim == 5:
            source_local_rot_mats = source_local_rot_mats[0]
        if not 0 <= source_frame < len(source_local_rot_mats):
            raise ValueError(
                "outbound Auto Route source frame is outside its canonical NPZ: "
                f"frame={source_frame}, frames={len(source_local_rot_mats)}"
            )

        default_template_path = self._resolve_runtime_path(
            os.environ.get(
                "MANUAL_ROUTE_DEFAULT_POSE_PATH",
                "data/g1_interactive_ik_projects/shared/manual_route_default_pose_g1.json",
            )
        )
        default_pose = json.loads(default_template_path.read_text(encoding="utf-8"))
        skeleton_names = [
            str(name) for name in default_pose.get("skeleton_bone_order_names", [])
        ]
        template_local_rot_mats = np.asarray(
            default_pose.get("local_joints_rot", []), dtype=np.float64
        )
        if template_local_rot_mats.shape != (len(skeleton_names), 3, 3):
            raise ValueError(
                "round-trip default template has inconsistent skeleton rotations: "
                f"names={len(skeleton_names)}, rotations={template_local_rot_mats.shape}"
            )
        local_rot_mats = np.asarray(
            source_local_rot_mats[source_frame], dtype=np.float64
        ).copy()
        if local_rot_mats.shape != template_local_rot_mats.shape:
            raise ValueError(
                "outbound canonical skeleton does not match the default template: "
                f"canonical={local_rot_mats.shape}, template={template_local_rot_mats.shape}"
            )
        repo_root = REPO_ROOT
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from scripts.retarget_npz_to_motionlib_pkl import parse_motion_mjcf

        recovery_motion_mjcf = repo_root / (
            "humanoidverse/data/robots/g1/"
            "g1_23dof_lock_wrist_fitmotionONLY.xml"
        )
        _, _, _, recovery_dof_names = parse_motion_mjcf(
            recovery_motion_mjcf
        )
        recovery_dof_names = [str(name) for name in recovery_dof_names]
        if recovery_dof.shape[1] != len(recovery_dof_names):
            raise ValueError(
                "recovery DOF width does not match its motion MJCF: "
                f"dof={recovery_dof.shape}, names={len(recovery_dof_names)}"
            )
        if source_dof.shape[1] != len(recovery_dof_names):
            raise ValueError(
                "outbound source DOF width does not match recovery motion MJCF: "
                f"source={source_dof.shape}, names={len(recovery_dof_names)}"
            )
        if source_extra_names != recovery_extra_names:
            raise ValueError(
                "outbound and recovery extra DOF names differ: "
                f"source={source_extra_names}, recovery={recovery_extra_names}"
            )
        # Kimodo's G1SKEL34 constraint coordinates use X for pitch-like
        # hinges (including knees and elbows), Z for roll, and Y for yaw.
        # This differs from the fitmotion pose_aa and from the raw G1 MJCF
        # body-local axes.  Constructing all 29 hinges in this one convention
        # makes the generated G1 qpos begin at the exact recovery endpoint.
        def skeleton_axis_for_joint(joint_name: str) -> np.ndarray:
            if "roll_joint" in joint_name:
                return np.asarray([0.0, 0.0, 1.0])
            if "yaw_joint" in joint_name:
                return np.asarray([0.0, 1.0, 0.0])
            if any(
                joint_kind in joint_name
                for joint_kind in ("pitch_joint", "knee_joint", "elbow_joint")
            ):
                return np.asarray([1.0, 0.0, 0.0])
            raise ValueError(
                f"unsupported round-trip recovery joint {joint_name!r}"
            )

        recovery_joint_deltas = [
            *zip(
                recovery_dof_names,
                recovery_dof[-1] - source_dof[source_frame],
                strict=True,
            ),
            *zip(
                recovery_extra_names,
                recovery_extra_dof[-1] - source_extra_dof[source_frame],
                strict=True,
            ),
        ]
        for joint_name, joint_delta in recovery_joint_deltas:
            skeleton_name = joint_name.replace("_joint", "_skel")
            if skeleton_name not in skeleton_names:
                raise ValueError(
                    f"recovery extra joint {skeleton_name!r} is absent from default skeleton"
                )
            skeleton_index = skeleton_names.index(skeleton_name)
            source_rotvec = sRot.from_matrix(
                local_rot_mats[skeleton_index]
            ).as_rotvec()
            local_rot_mats[skeleton_index] = sRot.from_rotvec(
                source_rotvec
                + skeleton_axis_for_joint(joint_name) * float(joint_delta)
            ).as_matrix()
        local_rot_mats[skeleton_names.index("pelvis_skel")] = np.eye(3)
        recovery_frame = int(len(recovery_dof) - 1)
        default_pose.update(
            {
                "terminal_hand": (
                    "LeftHand"
                    if str(state.get("gripper_side", "right")).lower() == "left"
                    else "RightHand"
                ),
                "root_y": float(recovery_root_trans[-1, 2]),
                "root_2d": [0.0, 0.0],
                "local_joints_rot": local_rot_mats.astype(float).tolist(),
                "source": {
                    "type": "roundtrip_post_place_recovery_terminal",
                    "motion": str(recovery_motion_path),
                    "source_frame": recovery_frame,
                    "canonical_calibration_motion": str(source_npz_path),
                    "canonical_calibration_frame": source_frame,
                },
            }
        )
        shoulder_roll_lift_rad = float(
            os.environ.get("ROUNDTRIP_DEFAULT_SHOULDER_ROLL_LIFT_RAD", "0.0")
        )
        if abs(shoulder_roll_lift_rad) > 1e-12:
            # The source route was already generated from the elevated default.
            # Mark it so build_auto_route_constraints does not apply the lift twice.
            default_pose["roundtrip_default_pose_adjustment"] = {
                "applied": True,
                "shoulder_roll_lift_rad": shoulder_roll_lift_rad,
                "left_shoulder_roll_delta_rad": shoulder_roll_lift_rad,
                "right_shoulder_roll_delta_rad": -shoulder_roll_lift_rad,
                "scope": "g1_bottle_roundtrip",
            }
        output_dir.mkdir(parents=True, exist_ok=True)
        leg = str(state.get("roundtrip_leg", "outbound"))
        output_path = output_dir / f"roundtrip_{leg}_post_place_default_pose.json"
        output_path.write_text(
            json.dumps(default_pose, indent=2) + "\n", encoding="utf-8"
        )
        state["roundtrip_return_left_pick_default_pose_path"] = str(output_path)
        logger.info(
            "Materialized round-trip {} post-place Auto Route default directly "
            "from recovery frame {}: {}",
            leg,
            recovery_frame,
            output_path,
        )
        return output_path

    def _start_roundtrip_route_tail_retreat(self, state: dict[str, Any]) -> bool:
        """Reverse-play 0.8 m of the preceding ordinary Auto Route."""

        try:
            place_result = state.get("place_result")
            if not isinstance(place_result, dict):
                raise ValueError("route-tail retreat requires the executed place result")
            route_motion_value = place_result.get("motion_file")
            append_summary = place_result.get("post_walk_ik_append")
            if not route_motion_value or not isinstance(append_summary, dict):
                raise ValueError(
                    "route-tail retreat requires the ordinary route motion and "
                    "its appended-place-IK boundary"
                )
            terminal_index_value = state.get("roundtrip_place_route_root_end_frame")
            if terminal_index_value is None:
                retained_frames = int(
                    append_summary.get("retained_generated_frames", 0)
                )
                if retained_frames < 2:
                    raise ValueError(
                        "ordinary place route has no reusable locomotion prefix"
                    )
                terminal_index_value = retained_frames - 1
            terminal_index = int(terminal_index_value)

            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_reversed_motion_segment import (
                build_reversed_route_tail_segment,
            )

            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            leg = str(state.get("roundtrip_leg", "outbound"))
            output_path = output_dir / f"roundtrip_{leg}_ordinary_route_tail_reverse.pkl"
            summary = build_reversed_route_tail_segment(
                self._resolve_runtime_path(route_motion_value),
                output_path,
                terminal_source_index=terminal_index,
                retreat_distance_m=float(
                    state.get("roundtrip_route_tail_retreat_distance_m", 0.8)
                ),
                end_hold_frames=int(
                    state.get("roundtrip_route_tail_retreat_hold_frames", 45)
                ),
            )
            state["roundtrip_route_tail_retreat_motion_file"] = str(output_path)
            state["roundtrip_route_tail_retreat_summary"] = summary
            state["roundtrip_route_tail_retreat_goal_pose"] = {
                "position": list(summary["end_root_position"]),
            }
            state["roundtrip_route_tail_retreat_settle_start_timer"] = None
            state["roundtrip_route_tail_retreat_settle_stable_steps"] = 0
            state["roundtrip_route_tail_retreat_settle_last_evaluated_timer"] = None
            self.replace_active_motion(output_path)
            self._force_stand_reference = False
            state["stage"] = "track_roundtrip_route_tail_retreat"
            state["stage_logged"] = None
            self._motion_tracking_timer = 0
            self.motion_time = 0.0
            self.ref_motion_phase = 0.0
            self._reset_motion_advance_state()
            self._invalidate_motion_reference_cache()
            if "ref_motion_phase" in self.history_handler.history.keys():
                self.history_handler.history["ref_motion_phase"] *= 0
            logger.info(
                "Starting literal reverse playback of the preceding ordinary "
                "Auto Route tail: leg={}, distance={:.3f}m, moving_frames={}, "
                "new_planning=False, motion={}.",
                leg,
                float(summary["actual_retreat_path_distance_m"]),
                int(summary["moving_frames"]),
                output_path,
            )
            return True
        except Exception as exc:
            logger.exception(
                "Could not build/start ordinary Auto Route tail retreat: {}", exc
            )
            return False

    def _begin_pick_place_roundtrip_return(self, state: dict[str, Any]) -> None:
        outbound_place_result = state.get("place_result")
        outbound_object_name = str(state["pick_object_target_name"])
        return_object_name = str(
            state.get("roundtrip_return_object_name", "red_bottle")
        )
        state["roundtrip_outbound_object_name"] = outbound_object_name
        state["pick_object_target_name"] = return_object_name
        live_pose_getter = getattr(self, "get_pick_place_live_object_pose", None)
        state["roundtrip_return_pick_object_pose"] = None
        if callable(live_pose_getter):
            return_object_pose = live_pose_getter(return_object_name)
            if isinstance(return_object_pose, dict):
                state["roundtrip_return_pick_object_pose"] = {
                    "position": np.asarray(
                        return_object_pose["position"], dtype=np.float64
                    ).tolist(),
                    "quaternion_wxyz": np.asarray(
                        return_object_pose["quaternion_wxyz"], dtype=np.float64
                    ).tolist(),
                }
        runtime_scene_metadata = self._write_runtime_scene_metadata(
            state["scene_metadata_path"],
            output_tag=f"roundtrip_left_pick_attempt_{state['attempt_index']:03d}",
        )
        outbound_pick_table = str(state["pick_table_name"])
        outbound_place_table = str(state["place_table_name"])
        state["has_object"] = False
        state["pick_motion_started"] = False
        state["place_motion_started"] = False
        # Preclose timing is hand- and grasp-specific.  Carrying the outbound
        # right-hand latch into the return leg makes the left hand close during
        # navigation, long before it reaches the red bottle.
        state["gripper_terminal_preclose_started"] = False
        state["gripper_close_latched"] = False
        state["gripper_close_start_step"] = None
        self.set_pick_place_gripper_side("left")
        # The return motion already ends at an exact-runtime-MJCF left-arm IK.
        # Keep the controller unified: do not add a Cartesian/spatial-IK phase
        # after whole-body motion tracking has reached that terminal pose.
        state["pre_grasp_align_steps"] = 0
        state["g1_live_pose_hand_alignment_enabled"] = False
        if getattr(self, "pick_place_joint_pid_enabled", False):
            self.pick_place_joint_pid_active_stages.discard("close_gripper")
        logger.info(
            "Switched dual-bottle return pickup from {!r} to {!r}; left-pick "
            "terminal control remains unified motion tracking with a measured "
            "distance gate before physical closure.",
            outbound_object_name,
            return_object_name,
        )
        if not config_bool(state.get("roundtrip_pure_physics", False)):
            table_collision_disabler = getattr(
                self,
                "disable_pick_place_robot_table_collisions",
                None,
            )
            if callable(table_collision_disabler):
                state["roundtrip_disabled_robot_table_collisions"] = (
                    table_collision_disabler()
                )
        state["roundtrip_leg"] = "return"
        state["roundtrip_place_correction_count"] = 0
        state["roundtrip_place_final_hold_start_step"] = None
        state["roundtrip_place_terminal_root_position"] = None
        state["roundtrip_place_table_facing_yaw_rad"] = None
        state["roundtrip_place_route_root_end_frame"] = None
        state["roundtrip_place_route_summary_path"] = None
        state["roundtrip_pre_release_facing_hold_start_timer"] = None
        state["roundtrip_pre_release_facing_stable_steps"] = 0
        state["roundtrip_pre_release_facing_last_evaluated_timer"] = None
        state["roundtrip_place_current_gripper_target"] = None
        state["pick_table_name"] = outbound_place_table
        state["place_table_name"] = outbound_pick_table
        state["place_object_target_name"] = str(state["roundtrip_return_target_name"])
        state["scene_metadata_path"] = str(runtime_scene_metadata)
        state["approach_prompt"] = "walk to the bottle and stop with the left wrist aligned for grasping"
        state["place_prompt"] = "keep the bottle grasped, return to the first table, and stop in an upright pre-place pose"
        state["approach_prompt_texts"] = None
        state["approach_prompt_num_frames"] = None
        state["approach_constraints_override_path"] = None
        state["approach_num_frames_override"] = None
        state["approach_root_waypoints_scene_xy"] = None
        state["ik_grasp_append_enabled"] = True
        # Return carry generation only needs the dense route.  Its terminal
        # placement IK was already solved by the round-trip builder and is
        # appended locally after generation, so skip the server's redundant
        # preflight IK gate for this leg.
        state["place_ik_grasp_root_enabled"] = False
        state["place_constraints_override_path"] = None
        state["place_num_frames_override"] = None
        state["place_root_waypoints_scene_xy"] = None
        state["approach_motion_file"] = None
        state["approach_result"] = None
        state["approach_kimodo_npz"] = None
        state["approach_constraints_file"] = None
        state["approach_ready"] = False
        state["approach_error"] = None
        state["place_motion_file"] = None
        state["place_result"] = None
        state["place_ready"] = False
        state["place_error"] = None
        state["transport_grasp_constraint"] = None
        state["physical_transport_transform"] = None
        state["active_pick_target_locked"] = None
        state["use_live_pick_place_target"] = True
        state["release_constraint_deactivated"] = False
        state["release_settle_start_step"] = None
        state["release_pre_settle_start_step"] = None
        state["release_pre_settle_stable_steps"] = 0
        state["pickup_contact_consecutive_steps"] = 0
        state["pickup_close_diagnostic_logged"] = False
        state["virtual_center_capture_logged"] = False
        state["transport_contact_loss_consecutive_steps"] = 0
        # This is a continuous physical leg transition. The just-completed
        # local post-place recovery plus reversed ordinary-route tail already
        # left MuJoCo at a known Auto Route frame; never teleport/reset it.
        state["reset_to_motion_start_before_pick_tracking"] = False
        state["roundtrip_continuous_pick_transition"] = True
        state["stand_pre_switch_aligned_motion_file"] = None
        state["stand_pre_switch_aligned_for_motion_file"] = None
        self._reset_pick_place_stand_pre_switch_stabilization_state()
        state["stage"] = "warmup_to_pick"
        state["stage_logged"] = None
        try:
            metadata_path = self._resolve_runtime_path(runtime_scene_metadata)
            runtime_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            repo_root = REPO_ROOT
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from scripts.solve_grasp_root_ik_g1 import solve_grasp_root_ik

            left_solver_metadata, opposite_side_seed = (
                metadata_with_robot_on_opposite_table_side(
                    runtime_metadata,
                    str(state["pick_table_name"]),
                    target_object_name=str(state["pick_object_target_name"]),
                    seed_clearance_m=float(
                        os.environ.get("ROUNDTRIP_LEFT_FAR_SIDE_IK_SEED_CLEARANCE_M", "0.60")
                    ),
                )
            )
            state["roundtrip_return_opposite_side_ik_seed"] = opposite_side_seed
            logger.info(
                "Selecting the left-pick terminal root on the true opposite side "
                "of table {}: live_root={}, IK_seed={} (Auto Route remains unchanged).",
                state["pick_table_name"],
                np.round(opposite_side_seed["live_root_position"][:2], 4).tolist(),
                np.round(opposite_side_seed["ik_seed_root_position"][:2], 4).tolist(),
            )

            left_pick_clearance_m = float(
                os.environ.get(
                    "ROUNDTRIP_LEFT_PICK_ROOT_TABLE_CLEARANCE_M",
                    str(state.get("ik_root_table_clearance_m", 0.28)),
                )
            )
            left_ik_kwargs = {
                "target_object_name": str(state["pick_object_target_name"]),
                "target_table_name": str(state["pick_table_name"]),
                "gripper_side": "left",
                "robot_standoff": left_pick_clearance_m,
                "root_table_clearance_m": left_pick_clearance_m,
                "max_waist_roll_rad": float(state.get("ik_max_waist_roll_rad", 0.005)),
                "max_waist_pitch_rad": float(state.get("ik_max_waist_pitch_rad", 0.45)),
            }
            left_ik = solve_grasp_root_ik(
                left_solver_metadata,
                **left_ik_kwargs,
            )
            # Match the proven right-hand pickup geometry and terminal motion
            # structure. Reflect its object-relative approach coordinate for
            # the opposite table side, and apply the one fixed endpoint
            # rotation that keeps the physical left palm facing robot-right.
            # Neither transform has an empirical backoff/XYZ tuning parameter.
            right_authored_center_position = np.asarray(
                left_ik["target_gripper_center_position"], dtype=np.float64
            )
            right_authored_center_quaternion_wxyz = list(
                quat_normalize_wxyz(
                    left_ik["target_gripper_center_quaternion_wxyz"]
                )
            )
            live_object_pose = state.get("roundtrip_return_pick_object_pose")
            if not isinstance(live_object_pose, dict):
                raise ValueError(
                    "opposite-side left pickup requires the live object pose"
                )
            left_table_constraint = left_ik.get("table_constraint") or {}
            left_center_position = opposite_side_grasp_center_position(
                live_object_pose["position"],
                right_authored_center_position,
                approach_axis=int(left_table_constraint["approach_axis"]),
            )
            # The whole-body tracker retains a small outward terminal residual
            # at this long opposite-side reach.  Encode the desired extra
            # insertion in the authored grasp reference itself; runtime remains
            # ordinary motion tracking with no Cartesian correction or state
            # modification.
            left_terminal_insertion_depth_m = max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_LEFT_TERMINAL_INSERTION_DEPTH_M", "0.0"
                    )
                ),
            )
            object_position = np.asarray(
                live_object_pose["position"], dtype=np.float64
            )
            object_to_center = left_center_position - object_position
            object_to_center_norm = float(np.linalg.norm(object_to_center[:2]))
            if (
                left_terminal_insertion_depth_m > 0.0
                and object_to_center_norm > 1e-8
            ):
                insertion_direction = np.zeros(3, dtype=np.float64)
                insertion_direction[:2] = (
                    object_to_center[:2] / object_to_center_norm
                )
                left_center_position = (
                    left_center_position
                    - insertion_direction * left_terminal_insertion_depth_m
                )
            palm_right_quaternion_wxyz = (
                left_robot_right_palm_authored_roll_grasp_center_quaternion_wxyz(
                    float(left_ik["root_yaw_rad"]),
                    right_authored_center_quaternion_wxyz,
                )
            )
            left_ik = solve_grasp_root_ik(
                left_solver_metadata,
                target_frame_mode="gripper-center",
                target_gripper_center_position=left_center_position,
                target_gripper_center_quaternion_wxyz=(
                    palm_right_quaternion_wxyz
                ),
                **left_ik_kwargs,
            )
            left_ik["roundtrip_left_grasp_pipeline"] = (
                "right_pick_structure_with_left_palm_right_rotation"
            )
            left_ik["roundtrip_right_authored_grasp_center_position"] = (
                right_authored_center_position.tolist()
            )
            left_ik[
                "roundtrip_right_authored_grasp_center_quaternion_wxyz"
            ] = list(right_authored_center_quaternion_wxyz)
            left_ik["roundtrip_left_orientation_mode"] = (
                "canonical_palm_right_zero_twist"
            )
            left_ik["roundtrip_opposite_side_mirrored_grasp_center_position"] = (
                left_center_position.tolist()
            )
            left_ik["roundtrip_left_terminal_insertion_depth_m"] = float(
                left_terminal_insertion_depth_m
            )
            left_table_constraint = left_ik.get("table_constraint") or {}
            if (
                int(left_table_constraint.get("approach_axis", -1))
                != int(opposite_side_seed["approach_axis"])
                or float(left_table_constraint.get("approach_sign", 0.0))
                != float(opposite_side_seed["far_sign"])
            ):
                raise ValueError(
                    "left-pick IK did not remain on the requested opposite "
                    f"table side: seed={opposite_side_seed}, "
                    f"constraint={left_table_constraint}"
                )
            live_upright_error_deg = float("nan")
            live_target_pose_mode = "authored-left-palm-right"
            fallen_topdown_height_offset_m = 0.0
            fallen_topdown_long_axis_yaw_offset_deg = 0.0
            if isinstance(live_object_pose, dict):
                live_upright_error_deg = upright_error_deg_from_quaternion_wxyz(
                    live_object_pose.get("quaternion_wxyz")
                )
            max_position_error_m = float(
                os.environ.get(
                    "ROUNDTRIP_LEFT_ROUTE_IK_MAX_POSITION_ERROR_M",
                    state.get("ik_grasp_max_position_error_m", 0.020),
                )
            )
            max_rotation_error_deg = float(
                os.environ.get(
                    "ROUNDTRIP_LEFT_ROUTE_IK_MAX_ROTATION_ERROR_DEG",
                    state.get("ik_grasp_max_rotation_error_deg", 5.0),
                )
            )
            min_joint_margin_rad = float(
                state.get("ik_grasp_min_joint_margin_rad", 0.0)
            )
            left_ik_acceptable = (
                float(left_ik.get("position_error_m", float("inf")))
                <= max_position_error_m
                and float(left_ik.get("rotation_error_deg", float("inf")))
                <= max_rotation_error_deg
                and float(left_ik.get("min_controlled_joint_margin_rad", -float("inf")))
                >= min_joint_margin_rad
            )
            fallen_threshold_deg = float(
                os.environ.get("ROUNDTRIP_LEFT_FALLEN_THRESHOLD_DEG", "45.0")
            )
            fallen_pose = (
                isinstance(live_object_pose, dict)
                and np.isfinite(live_upright_error_deg)
                and live_upright_error_deg >= fallen_threshold_deg
            )
            if fallen_pose and config_bool(
                state.get("roundtrip_left_fallen_topdown_enabled", False)
            ):
                # A side grasp can be numerically feasible yet nearly singular
                # after the bottle falls. Always prefer the top-down family for
                # a classified fallen pose; do not let that marginal side grasp
                # suppress the physically appropriate approach.
                left_ik_acceptable = False
                fallen_topdown_height_offset_m = float(
                    os.environ.get(
                        "ROUNDTRIP_LEFT_FALLEN_CENTER_HEIGHT_OFFSET_M", "0.03"
                    )
                )
                topdown_ik_kwargs = dict(left_ik_kwargs)
                topdown_ik_kwargs["max_waist_roll_rad"] = max(
                    float(topdown_ik_kwargs["max_waist_roll_rad"]),
                    float(
                        os.environ.get(
                            "ROUNDTRIP_LEFT_FALLEN_MAX_WAIST_ROLL_RAD", "0.12"
                        )
                    ),
                )
                raw_topdown_offsets = os.environ.get(
                    "ROUNDTRIP_LEFT_FALLEN_LONG_AXIS_YAW_OFFSETS_DEG",
                    "0,-45,-90,-135,45,90,135,180",
                )
                topdown_offsets = [
                    float(value.strip())
                    for value in raw_topdown_offsets.split(",")
                    if value.strip()
                ]
                topdown_results = []
                for candidate_offset_deg in topdown_offsets:
                    topdown_center_position, topdown_center_quaternion = (
                        fallen_bottle_topdown_grasp_center_pose(
                            live_object_pose["position"],
                            live_object_pose["quaternion_wxyz"],
                            center_height_offset_m=(
                                fallen_topdown_height_offset_m
                            ),
                            long_axis_yaw_offset_deg=candidate_offset_deg,
                        )
                    )
                    topdown_candidate = solve_grasp_root_ik(
                        left_solver_metadata,
                        target_frame_mode="gripper-center",
                        target_gripper_center_position=topdown_center_position,
                        target_gripper_center_quaternion_wxyz=(
                            topdown_center_quaternion
                        ),
                        rotation_weight=float(
                            os.environ.get(
                                "ROUNDTRIP_LEFT_FALLEN_ROTATION_WEIGHT", "1.5"
                            )
                        ),
                        **topdown_ik_kwargs,
                    )
                    topdown_acceptable = (
                        float(
                            topdown_candidate.get(
                                "position_error_m", float("inf")
                            )
                        )
                        <= max_position_error_m
                        and float(
                            topdown_candidate.get(
                                "rotation_error_deg", float("inf")
                            )
                        )
                        <= max_rotation_error_deg
                        and float(
                            topdown_candidate.get(
                                "min_controlled_joint_margin_rad", -float("inf")
                            )
                        )
                        >= min_joint_margin_rad
                    )
                    topdown_results.append(
                        {
                            "long_axis_yaw_offset_deg": candidate_offset_deg,
                            "acceptable": topdown_acceptable,
                            "position_error_m": float(
                                topdown_candidate.get(
                                    "position_error_m", float("inf")
                                )
                            ),
                            "rotation_error_deg": float(
                                topdown_candidate.get(
                                    "rotation_error_deg", float("inf")
                                )
                            ),
                            "min_controlled_joint_margin_rad": float(
                                topdown_candidate.get(
                                    "min_controlled_joint_margin_rad", -float("inf")
                                )
                            ),
                        }
                    )
                    left_ik = topdown_candidate
                    if not topdown_acceptable:
                        continue
                    fallen_topdown_long_axis_yaw_offset_deg = (
                        candidate_offset_deg
                    )
                    topdown_candidate["roundtrip_fallen_topdown_candidate"] = {
                        "acceptable": True,
                        "upright_error_deg": live_upright_error_deg,
                        "fallen_threshold_deg": fallen_threshold_deg,
                        "center_height_offset_m": fallen_topdown_height_offset_m,
                        "long_axis_yaw_offset_deg": candidate_offset_deg,
                        "max_waist_roll_rad": float(
                            topdown_ik_kwargs["max_waist_roll_rad"]
                        ),
                        "candidate_results": topdown_results,
                    }
                    left_ik = topdown_candidate
                    left_ik_acceptable = True
                    live_target_pose_mode = "fallen-topdown-long-axis"
                    logger.info(
                        "Selected top-down live fallen-bottle grasp: "
                        "upright_error={:.2f}deg, long_axis_offset={:.1f}deg, "
                        "position_error={:.4f}m, rotation_error={:.2f}deg, "
                        "joint_margin={:.4f}rad.",
                        live_upright_error_deg,
                        candidate_offset_deg,
                        float(left_ik["position_error_m"]),
                        float(left_ik["rotation_error_deg"]),
                        float(left_ik["min_controlled_joint_margin_rad"]),
                    )
                    break
            if not left_ik_acceptable:
                raise ValueError(
                    "no reachable left-hand grasp for the live bottle pose: "
                    f"upright_error={live_upright_error_deg:.2f}deg, "
                    f"position_error={float(left_ik.get('position_error_m', float('inf'))):.4f}m, "
                    f"rotation_error={float(left_ik.get('rotation_error_deg', float('inf'))):.2f}deg"
                )
            live_grasp_center_position = np.asarray(
                left_ik["target_gripper_center_position"], dtype=np.float64
            )
            live_grasp_center_quaternion = quat_normalize_wxyz(
                left_ik["target_gripper_center_quaternion_wxyz"]
            )
            terminal_left_ik = copy.deepcopy(left_ik)
            requested_pregrasp_clearance_m = max(
                0.0,
                float(
                    os.environ.get(
                        "ROUNDTRIP_LEFT_PREGRASP_CLEARANCE_M", "0.075"
                    )
                ),
            )
            pregrasp_clearance_candidates_m = [requested_pregrasp_clearance_m]
            if live_target_pose_mode == "fallen-topdown-long-axis":
                raw_clearances = os.environ.get(
                    "ROUNDTRIP_LEFT_FALLEN_PREGRASP_CLEARANCES_M",
                    "0.06,0.04",
                )
                pregrasp_clearance_candidates_m = []
                for token in raw_clearances.split(","):
                    token = token.strip()
                    if not token:
                        continue
                    candidate_clearance_m = max(0.0, float(token))
                    if not any(
                        abs(candidate_clearance_m - existing) <= 1e-9
                        for existing in pregrasp_clearance_candidates_m
                    ):
                        pregrasp_clearance_candidates_m.append(
                            candidate_clearance_m
                        )
                if not pregrasp_clearance_candidates_m:
                    pregrasp_clearance_candidates_m = [
                        min(requested_pregrasp_clearance_m, 0.06)
                    ]
            pregrasp_candidate_results = []
            route_left_ik = None
            pregrasp_clearance_m = 0.0
            for candidate_clearance_m in pregrasp_clearance_candidates_m:
                if candidate_clearance_m <= 1e-8:
                    route_left_ik = copy.deepcopy(left_ik)
                    break
                pregrasp_center_position = live_grasp_center_position + np.asarray(
                    rotate_vector_wxyz(
                        live_grasp_center_quaternion,
                        [0.0, 0.0, -candidate_clearance_m],
                    ),
                    dtype=np.float64,
                )
                pregrasp_ik_kwargs = dict(left_ik_kwargs)
                if live_target_pose_mode == "fallen-topdown-long-axis":
                    pregrasp_ik_kwargs["max_waist_roll_rad"] = max(
                        float(pregrasp_ik_kwargs["max_waist_roll_rad"]),
                        float(
                            os.environ.get(
                                "ROUNDTRIP_LEFT_FALLEN_MAX_WAIST_ROLL_RAD",
                                "0.12",
                            )
                        ),
                    )
                    pregrasp_ik_kwargs["rotation_weight"] = float(
                        os.environ.get(
                            "ROUNDTRIP_LEFT_FALLEN_ROTATION_WEIGHT", "1.5"
                        )
                    )
                candidate_route_left_ik = solve_grasp_root_ik(
                    left_solver_metadata,
                    target_frame_mode="gripper-center",
                    target_gripper_center_position=pregrasp_center_position,
                    target_gripper_center_quaternion_wxyz=(
                        live_grasp_center_quaternion
                    ),
                    **pregrasp_ik_kwargs,
                )
                route_ik_acceptable = (
                    float(
                        candidate_route_left_ik.get(
                            "position_error_m", float("inf")
                        )
                    )
                    <= max_position_error_m
                    and float(
                        candidate_route_left_ik.get(
                            "rotation_error_deg", float("inf")
                        )
                    )
                    <= max_rotation_error_deg
                    and float(
                        candidate_route_left_ik.get(
                            "min_controlled_joint_margin_rad", -float("inf")
                        )
                    )
                    >= min_joint_margin_rad
                )
                pregrasp_candidate_results.append(
                    {
                        "clearance_m": candidate_clearance_m,
                        "acceptable": route_ik_acceptable,
                        "position_error_m": float(
                            candidate_route_left_ik.get(
                                "position_error_m", float("inf")
                            )
                        ),
                        "rotation_error_deg": float(
                            candidate_route_left_ik.get(
                                "rotation_error_deg", float("inf")
                            )
                        ),
                        "min_controlled_joint_margin_rad": float(
                            candidate_route_left_ik.get(
                                "min_controlled_joint_margin_rad", -float("inf")
                            )
                        ),
                    }
                )
                if route_ik_acceptable:
                    route_left_ik = candidate_route_left_ik
                    pregrasp_clearance_m = candidate_clearance_m
                    break
            if route_left_ik is None:
                raise ValueError(
                    "left-hand pregrasp IK is unreachable for the live bottle pose: "
                    f"candidates={pregrasp_candidate_results}"
                )
            if pregrasp_clearance_m > 1e-8:
                route_left_ik["roundtrip_live_grasp_target_position"] = (
                    live_grasp_center_position.tolist()
                )
                route_left_ik["roundtrip_live_grasp_target_quaternion_wxyz"] = list(
                    live_grasp_center_quaternion
                )
                route_left_ik["roundtrip_left_pregrasp_clearance_m"] = (
                    pregrasp_clearance_m
                )
                route_left_ik["roundtrip_left_pregrasp_candidates"] = (
                    pregrasp_candidate_results
                )
                left_ik = route_left_ik
            for ik_payload in (left_ik, terminal_left_ik):
                ik_payload["roundtrip_live_object_pose"] = copy.deepcopy(
                    live_object_pose
                )
                ik_payload["roundtrip_live_object_upright_error_deg"] = (
                    live_upright_error_deg
                )
                ik_payload["roundtrip_live_pose_equivariant"] = True
            output_dir = self._resolve_runtime_path(state["kimodo_motion_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            ik_path = output_dir / "roundtrip_return_left_pick_root_ik.json"
            ik_path.write_text(json.dumps(left_ik, indent=2) + "\n", encoding="utf-8")
            state["roundtrip_return_left_pick_ik_result_path"] = str(ik_path)
            terminal_ik_path = (
                output_dir / "roundtrip_return_left_pick_terminal_root_ik.json"
            )
            if pregrasp_clearance_m > 1e-8:
                terminal_ik_path.write_text(
                    json.dumps(terminal_left_ik, indent=2) + "\n",
                    encoding="utf-8",
                )
                state["roundtrip_return_left_pick_terminal_ik_result_path"] = str(
                    terminal_ik_path
                )
            else:
                state.pop(
                    "roundtrip_return_left_pick_terminal_ik_result_path", None
                )
            state["roundtrip_return_left_pick_runtime_target"] = {
                "position": live_grasp_center_position.tolist(),
                "quaternion_wxyz": list(live_grasp_center_quaternion),
                # This is the exact pose measured after physical release and
                # local recovery.  Keep it fixed during the approach: if the
                # open hand later moves the bottle, that is a collision to
                # avoid rather than a new target to chase.
                "pose_mode": "planned-live-pose",
                "planning_pose_mode": live_target_pose_mode,
                "fallen_center_height_offset_m": fallen_topdown_height_offset_m,
                "fallen_long_axis_yaw_offset_deg": (
                    fallen_topdown_long_axis_yaw_offset_deg
                ),
                "planned_object_pose": copy.deepcopy(live_object_pose),
            }
            if config_bool(state.get("roundtrip_direct_left_pick_enabled", False)):
                direct_started_wall_time = time.time()
                direct_motion_path, direct_ik, append_summary = (
                    self._build_roundtrip_direct_left_pick_motion(
                        state,
                        left_ik,
                        output_dir,
                    )
                )
                direct_ik_path = str(append_summary["fixed_root_ik_json"])
                state["roundtrip_return_left_pick_ik_result_path"] = direct_ik_path
                state["roundtrip_return_left_pick_direct_ik"] = direct_ik
                state["roundtrip_return_left_pick_direct_ik_append"] = append_summary
                state["approach_motion_file"] = str(direct_motion_path)
                state["approach_result"] = {
                    "motion_file": str(direct_motion_path),
                    "source": "roundtrip_direct_fixed_root_left_pick",
                    "post_walk_left_pick_ik_append": append_summary,
                    "constraints": None,
                    "kimodo_npz": None,
                }
                state["approach_constraints_file"] = None
                state["approach_kimodo_npz"] = None
                state["approach_request_kwargs"] = None
                state["place_request_kwargs"] = None
                state["approach_request_started_wall_time"] = (
                    direct_started_wall_time
                )
                state["approach_request_finished_wall_time"] = time.time()
                state["approach_request_motion_name"] = (
                    f"roundtrip_return_left_pick_direct_{state['attempt_index']:03d}"
                )
                state["approach_ready"] = True
                state["approach_error"] = None
                state["approach_user_approved"] = (
                    not config_bool(state.get("manual_motion_approval", False))
                    and not config_bool(state.get("web_ui_attached", False))
                )
                logger.info(
                    "Built direct fixed-root left-hand regrasp from the post-place "
                    "recovery pose: no Auto Route, no root translation, no body "
                    "turn; motion={}, append={}.",
                    direct_motion_path,
                    append_summary,
                )
                return

            if not isinstance(outbound_place_result, dict):
                raise ValueError(
                    "round-trip return is missing the executed outbound place result"
                )
            return_default_pose_path = (
                self._write_roundtrip_return_route_default_pose(
                    state,
                    outbound_place_result,
                    output_dir,
                )
            )
            constraints_path = output_dir / "roundtrip_return_left_pick_manual_constraints.json"
            summary_path = output_dir / "roundtrip_return_left_pick_manual_constraints.summary.json"
            start_position = np.asarray(getattr(self, "pos", [0.0, 0.0, 0.0]), dtype=np.float64)
            start_yaw = float(np.asarray(getattr(self, "rpy", [0.0, 0.0, 0.0]), dtype=np.float64)[2])
            # The pregrasp solve exists to shape the open-hand approach, not
            # to choose the manipulation stance.  Navigate to the root pose
            # selected by the exact live-object grasp IK, then append the
            # pregrasp and terminal insertion at that fixed endpoint.
            goal_position = np.asarray(
                terminal_left_ik["root_position"], dtype=np.float64
            )
            goal_yaw = float(terminal_left_ik["root_yaw_rad"])
            frames = int(state.get("roundtrip_left_pick_manual_route_frames", 240))
            command = [
                sys.executable,
                "scripts/build_auto_route_constraints.py",
                "--scene-metadata", str(metadata_path),
                "--start", str(float(start_position[0])), str(float(start_position[1])), str(start_yaw),
                "--goal", str(float(goal_position[0])), str(float(goal_position[1])), str(goal_yaw),
                "--output", str(constraints_path),
                "--summary-output", str(summary_path),
                "--frames", str(frames),
                "--default-pose-path", str(return_default_pose_path),
                "--target-object-name", str(state["pick_object_target_name"]),
                "--gripper-side", "left",
                "--carry-only",
                "--preserve-start-pose",
                "--kimodo-device", str(os.environ.get("KIMODO_DEVICE", "cuda:0")),
                "--anchor-min-distance-m", "0.01",
            ]
            completed = subprocess.run(
                command,
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
                timeout=float(os.environ.get("ROUNDTRIP_MANUAL_ROUTE_TIMEOUT_S", "180")),
            )
            if completed.returncode != 0:
                raise RuntimeError(completed.stderr or completed.stdout)
            state["approach_constraints_override_path"] = str(constraints_path)
            state["approach_num_frames_override"] = frames
            state["approach_prompt_texts"] = ["."]
            state["approach_prompt_num_frames"] = [frames]
            logger.info(
                "Built reset-free Auto Route constraints for round-trip left pick: {} -> {}, constraints={}",
                np.round(start_position[:2], 4).tolist(),
                np.round(goal_position[:2], 4).tolist(),
                constraints_path,
            )
        except Exception as exc:
            state["approach_error"] = f"round-trip left approach construction failed: {exc}"
            logger.exception("Could not build round-trip left-pick approach: {}", exc)
            return
        state["approach_request_kwargs"] = self._build_pick_motion_request_kwargs(state)
        state["place_request_kwargs"] = None
        self._start_motion_request_thread("approach", state["approach_request_kwargs"])
        approach_thread = state.get("approach_thread")
        if isinstance(approach_thread, threading.Thread):
            logger.info(
                "Pausing MuJoCo integration while the round-trip left-hand approach is replanned."
            )
            approach_thread.join(timeout=float(state.get("motion_request_timeout_s", 900.0)))
            if approach_thread.is_alive():
                state["approach_error"] = "left-hand round-trip replanning timed out"
        logger.info(
            "Round-trip outbound placement verified; replanning from the live scene with the left hand "
            "for table {} -> {}.",
            state["pick_table_name"],
            state["place_table_name"],
        )
