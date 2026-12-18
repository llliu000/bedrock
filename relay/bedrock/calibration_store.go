package bedrock

import (
	"context"
	"strconv"
	"strings"
	"time"

	"github.com/QuantumNous/new-api/common"
)

const (
	calibrationRedisPrefix = "newapi:bedrock:calibration:"
	calibrationRedisIndex  = "newapi:bedrock:calibration:index"
	calibrationRedisTTL    = 24 * time.Hour
)

// calibrationBackend is the shared calibration store. Redis is the default
// implementation; tests can substitute an in-memory backend.
type calibrationBackend interface {
	Add(pool, model string, estimate, actual int64) CalibrationStats
	Get(pool, model string) (CalibrationStats, bool)
	List() []CalibrationStats
}

var calibrationShared calibrationBackend = redisCalibrationBackend{}
var calibrationSharedEnabled = func() bool {
	return common.RedisEnabled && common.RDB != nil
}

func calibrationRedisKey(pool, model string) string {
	return calibrationRedisPrefix + pool + ":" + model
}

// redisCalibrationBackend keeps one hash per pool/model and an index set of
// known pool/model pairs so every instance reads the same aggregate.
type redisCalibrationBackend struct{}

func (redisCalibrationBackend) Add(pool, model string, estimate, actual int64) CalibrationStats {
	ctx := context.Background()
	key := calibrationRedisKey(pool, model)
	pipe := common.RDB.TxPipeline()
	pipe.HIncrBy(ctx, key, "estimate_sum", estimate)
	pipe.HIncrBy(ctx, key, "actual_sum", actual)
	pipe.HIncrBy(ctx, key, "samples", 1)
	pipe.HSet(ctx, key, "pool", pool, "model", model)
	pipe.Expire(ctx, key, calibrationRedisTTL)
	_, _ = pipe.Exec(ctx)
	_ = common.RDB.SAdd(ctx, calibrationRedisIndex, pool+"/"+model).Err()
	_ = common.RDB.Expire(ctx, calibrationRedisIndex, calibrationRedisTTL).Err()
	stats := CalibrationStats{Pool: pool, Model: model, EstimateSum: estimate, ActualSum: actual, Samples: 1}
	if remote, ok := (redisCalibrationBackend{}).Get(pool, model); ok {
		stats = remote
	} else {
		stats.Factor = calibrationFactorOf(&stats)
	}
	return stats
}

func (redisCalibrationBackend) Get(pool, model string) (CalibrationStats, bool) {
	values, err := common.RDB.HGetAll(context.Background(), calibrationRedisKey(pool, model)).Result()
	if err != nil || len(values) == 0 {
		return CalibrationStats{}, false
	}
	stats := CalibrationStats{Pool: pool, Model: model}
	stats.EstimateSum, _ = strconv.ParseInt(values["estimate_sum"], 10, 64)
	stats.ActualSum, _ = strconv.ParseInt(values["actual_sum"], 10, 64)
	stats.Samples, _ = strconv.ParseInt(values["samples"], 10, 64)
	if stats.EstimateSum <= 0 || stats.Samples <= 0 {
		return CalibrationStats{}, false
	}
	stats.Factor = calibrationFactorOf(&stats)
	return stats, true
}

func (backend redisCalibrationBackend) List() []CalibrationStats {
	members, err := common.RDB.SMembers(context.Background(), calibrationRedisIndex).Result()
	if err != nil {
		return nil
	}
	stats := make([]CalibrationStats, 0, len(members))
	for _, member := range members {
		pool, model, ok := strings.Cut(member, "/")
		if !ok || pool == "" || model == "" {
			continue
		}
		if entry, ok := backend.Get(pool, model); ok {
			stats = append(stats, entry)
		}
	}
	return stats
}
