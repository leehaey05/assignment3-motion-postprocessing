# Assignment 3: Enhance the Quality of Motion Data

유튜브 점핑잭 영상에서 MediaPipe BlazePose로 3D 모션을 추출하고, 제공된 높이 보정과 직접 만든 후처리(스무딩 + 점프 높이 복원)를 적용해 전후를 비교한 과제입니다.

## 제출물

| 요구사항 | 위치 |
|---|---|
| 1. Modified Python code (.py) | [`scripts/`](scripts/) |
| 2. Before-and-after visualization (images or video) | PPT와 Unity 비교 영상으로 LMS에 별도 제출 |
| 3. Brief report (problem, method, results) | PPT 보고서로 LMS에 별도 제출 (요약은 아래 Problem / Method / Results) |

## 저장소 구조

```
├── README.md
└── scripts/
    ├── p1_create_raw_keypoints.py   # 키포인트 추출 (수정)
    ├── p1_2_post_processing.py      # 후처리 + 비교 (수정)
    └── plot_provided_only.py        # 제공된 방법 전후 그래프 (추가)
```

## 1. Problem

viser로 원본 3D 키포인트를 확인한 결과

- **바닥 뚫림:** BlazePose 3D 좌표는 골반이 원점이라 발이 바닥 아래(약 -0.8 m)에 위치
- **관절 떨림:** 손목, 발목 등 끝 관절이 프레임마다 흔들림
- **점프 손실:** 골반이 항상 원점에 고정되어, 점프해도 몸 전체가 올라가지 않음

## 2. Method

```
raw ──▶ 높이 보정 (제공) ─────────────────────────▶ target
raw ──▶ ① 스무딩 ──▶ ② 높이 보정 (제공) ──▶ ③ 점프 높이 복원 ──▶ final
```

**제공된 방법: 높이 보정** (`create_height_corrected_target()`, 수정 없이 사용)
- 매 프레임 두 발끝 중 낮은 쪽을 바닥(y=0)으로 맞춤

**① Savitzky-Golay 스무딩** (`savgol_smooth()`, 추가)
- 앞뒤 9프레임에 2차 곡선을 맞춰 잔떨림 제거, 동작의 꼭짓점은 유지
- 높이 보정 **전에** 적용해서 발의 떨림이 몸 전체로 퍼지는 것을 방지

**③ 점프 높이 복원** (`estimate_jump_height()`, 추가)
- 3D 좌표에는 점프 정보가 없으므로 2D 화면 좌표로 복원
- 점프 높이(m) = (바닥선 − 발 위치)[px] × 몸통 길이[m] / 몸통 길이[px]
- 높이 보정 **후에** 적용해서 높이 보정이 점프를 지우지 않도록 함

**코드 수정 내용**
- `p1_create_raw_keypoints.py`: 3D 좌표와 함께 **2D 화면 좌표, 해상도, fps도 저장** (점프 복원에 사용)
- `p1_2_post_processing.py`: `savgol_smooth()`, `estimate_jump_height()`, `create_final()` 추가, 수치 비교(`compute_metrics()`)와 그래프(`save_plots()`) 추가

## 3. Results

| 구분 | 바닥 뚫림 프레임 | 공중 프레임 | 최대 발 높이 | 전체 떨림 (mm/f²) |
|---|---|---|---|---|
| 원본 (raw) | 100% | 0% | -0.774 m | 20.40 |
| 제공된 방법 (target) | 0% | 0% | 0.000 m | 20.87 |
| 추가 후처리 (final) | 0% | 29.9% | 0.061 m | **7.56** |

- **제공된 높이 보정:** 바닥 뚫림 해결 (100% → 0%), 하지만 떨림은 약간 증가하고 점프는 사라짐
- **추가 후처리:** 떨림 약 64% 감소, 점프 복원 (최대 약 6 cm)
- **남은 한계:** 깊이(z) 추정 오차와 가려진 관절은 개선되지 않음, 점프 복원은 고정 카메라 영상에서만 가능

**Unity 비교 영상** (LMS에 별도 제출)

| 파일 | 내용 |
|---|---|
| `unity_target_height_correction.mp4` | 제공된 높이 보정만 적용 (발이 항상 바닥에 붙어 있음) |
| `unity_final_smooth_jump.mp4` | 추가 후처리 적용 (떨림 감소, 동작마다 작은 점프 복원) |

원본 영상의 점프 폭이 작아(최대 약 6 cm) 크게 눈에 띄지는 않지만, 추가 후처리 영상에서는 동작마다 발이 바닥에서 조금씩 떠오르고 캐릭터의 잔떨림이 줄어듦

## 실행 방법

```bash
python scripts/p1_create_raw_keypoints.py   # 키포인트 추출
python scripts/p1_2_post_processing.py      # 후처리 + 비교 (viser 실행)
python scripts/plot_provided_only.py        # 제공된 방법 전후 그래프 (선택)
```

- `p1_2_post_processing.py` 맨 위의 `VIS_MODE`를 `"raw"`, `"target"`, `"final"`로 바꾸면 viser에서 각 버전을 볼 수 있음
- 결과는 `data/processed/`에 저장됨 (`_final.csv`를 Unity에서 재생)

## 사용 영상

- 점핑잭: https://youtube.com/shorts/bT2iY8IjEU0
- 저작권 문제로 원본 영상과 추출 데이터는 저장소에 포함하지 않음
