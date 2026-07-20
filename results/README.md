# Evaluation results — KITTI 2011_09_30_drive_0027 (odometry seq 07)

GPS(`/kitti/oxts/gps/fix`)가 ground truth. 첫 fix = 원점(0,0,0), 초기 헤딩은
**IMU 절대 orientation의 첫 yaw**(-31.93°)로 +x에 정렬 (노드의 GpsGroundTruth와
`scripts/evaluate_trajectory.py`가 동일 규약 — GPS 변위 기반 정렬은 폴백).

## 2026-07-18 (IMU prior + frame-to-frame VO + 루프 클로저)

| Run | Plot | 상태 | ATE (optimized keyframes) |
|-----|------|------|---------------------------|
| run18 | `trajectory_run18_imu_aligned.png` | IMU 헤딩 정렬 적용 직후. 추적 구간이 GT에 밀착, 단 북서 직선에서 상실 → 재국소화로 복귀 | rmse 6.7m, median 2.9m (추적 구간만) |
| **run26** | `trajectory_run26_loop_closed.png` | **전 구간 무손실 + 루프 클로저 2회 발화** (kf548↔kf3: 인라이어 57, 보정 17.3m/18.8°, 키프레임 224개·포인트 23k 일괄 보정 → kf563↔kf3: 0.30m 수렴 확인) | **전 코스 rmse 14.9m (2D 9.7m), median 12.3m** |

run21~27 7회 연속 **트래킹 상실 0회** (frame-to-frame VO 폴백 + IMU 회전 prior +
PnP 합의율 게이트). 이전에 문제였던 (68,149) 부근 상실은 재발하지 않음.

### 진동(jitter) 억제 — run27 (`trajectory_run27_damped.png`)

신뢰도 가중 포즈 융합(`tracking.pose_fusion.*`: 대응점 적으면 IMU+등속 예측
쪽으로 감쇠) + PnP 합의 반경 8→5px (이동 물체 포인트 배제):

| 지표 (프레임 간 2차 차분 = 진동 프록시) | run26 (before) | run27 (after) |
|---|---|---|
| mean \|Δv\| | 0.498 m/frame² | **0.216 (−57%)** |
| p95 \|Δv\| | 2.174 m/frame² | **0.771 (−65%)** |

주의: 말미의 루프 클로저 발화는 종료 타이밍에 따라 런마다 발화/미발화가 갈림
(run26 발화, run27 미발화). 외형 검출 시도 주기(3키프레임)와 bag 종료 후 드레인
시간에 민감.

### 루프 보정 일관성 수정 — run29 (`trajectory_run29_full_chain.png`)

"루프 보정 시 포즈는 옮는데 서브맵이 안 옮는" 문제의 원인 3가지를 수정:
① 매핑 큐 대기 잡(최대 8개)이 보정 전 포즈로 삽입되어 서브맵을 옛 위치에
재생성 → 보정 delta로 큐 마이그레이션, ② GlobalGraph의 직전 키프레임 캐시
미갱신 → 보정 적용, ③ 프론트엔드 재앵커 가드(20m)가 정당한 루프 보정(20m+)을
기각 → 60m로 상향.

run29 체인 검증: 루프 2회 발화 → 각각 "migrated 8 queued keyframe jobs" →
"Tracking re-anchored (22.3m/19.5m)" — 지도·서브맵·트래킹이 한 좌표계로 동기화.
**전 코스 키프레임 ATE rmse 8.5m (2D 8.3m), median 7.7m** (현재 최고 기록),
트래킹 상실 0회.

남은 오차의 성격: 루프가 코스 양 끝만 구속하므로 중간 구간의 yaw 드리프트
(~10-20m 볼록함)가 잔존. 3m 이내로 가려면 ① frame-to-frame 구간 축소(서브맵
매칭 개선), ② 로컬 BA 재활성화(현재 비활성), ③ 중간 경유 루프 제약 추가가 필요.

## 2026-07-18 오전 (구버전, 참고용)

| Run | Plot | 비고 |
|-----|------|------|
| run15/16 | `trajectory_run15.png`, `run16` | GPS 변위 헤딩 정렬(오정렬 있음), 재국소화·루프 첫 동작 확인 런 |

재현:

```bash
python3 scripts/evaluate_trajectory.py \
  --result-bag results/result_bag_run26 \
  --kitti-bag ~/data/kitti/2011_09_30/2011_09_30_drive_0027_sync_bag \
  --plot trajectory.png
```
