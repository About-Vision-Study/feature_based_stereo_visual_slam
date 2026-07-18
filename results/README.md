# Evaluation results — KITTI 2011_09_30_drive_0027 (odometry seq 07)

2026-07-18, relocalization + loop closing 빌드로 녹화한 두 번의 검증 런.
GPS(`/kitti/oxts/gps/fix`)를 ground truth로 사용: 첫 fix가 원점(0,0,0),
초기 진행방향이 +x로 정렬됨 (SLAM 좌표계와 동일 규약).

| Run | Plot | 이벤트 | ATE (online odom) | ATE (optimized keyframes) |
|-----|------|--------|-------------------|---------------------------|
| run15 | `trajectory_run15.png` | 재국소화 1회 (inliers 25, GT 오차 1.69m 복귀), 루프 클로저 1회 (kf60↔kf0, drift 0.13m), odometry 점프 완화 5회, 그래프 실패 0 | rmse 219.1m | rmse 137.2m |
| run16 | `trajectory_run16.png` | 재국소화 1회 (inliers 37), 루프 클로저 1회 (kf121↔kf0, drift 0.15m), 점프 완화 5회, 그래프 실패 0 | rmse 132.5m | rmse 78.3m |

주의해서 읽을 점:

- 두 런 모두 **부트스트랩 직후 첫 좌회전(t≈2.5–5s)을 놓쳐** 전체 헤딩이
  틀어진 채 진행됨 → ATE 절대값이 큰 주원인. 이 실패는 런마다 확률적
  (스레드 타이밍 의존)이며, 첫 회전을 잡은 런(예: 이전 세션 run14)은 상실
  전 구간 키프레임 ATE가 8–13m 수준이었음.
- 상실 후 차량이 출발지로 복귀하자 재국소화가 출발 지역 키프레임을 잡아
  포즈를 복원했고(GT 대비 1.7m), 곧바로 루프 클로저가 발화해 pose graph가
  보정됨 — plot에서 시작점 부근 파란/빨간 궤적이 GT에 재부착되는 부분.
- 재국소화 점프(그래프상 141.7m)는 `odometry_jump_threshold_m`으로 감지되어
  시그마 ×100으로 완화됨 (그래프 왜곡 방지).

재현 방법:

```bash
# 노드 실행 + 결과 녹화 + bag 재생 (자세한 절차는 패키지 README 참고)
python3 scripts/evaluate_trajectory.py \
  --result-bag results/result_bag_run16 \
  --kitti-bag ~/data/kitti/2011_09_30/2011_09_30_drive_0027_sync_bag \
  --plot trajectory.png
```
