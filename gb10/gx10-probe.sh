#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
set -euo pipefail
trap 'echo "STOP line=$LINENO rc=$? cmd=$BASH_COMMAND" >&2' ERR
if [[ -d /sys/module/gx10_ro ]]; then echo "STOP gx10_ro already loaded"; exit 1; fi
k=$(uname -r)
dev=/sys/bus/arm_ffa/devices/arm-ffa-18
[[ $(cat /sys/class/dmi/id/board_name) == GX10 && $(cat "$dev/uuid") == 78b04d80-d21d-4986-8acb-467b60247ac5 && ! -L "$dev/driver" && ! -d /sys/module/gx10_ro ]] || { echo 'STOP: board, UUID or driver'; exit 1; }
d=$(mktemp -d)
cd "$d"
echo "Build $d"
echo 'obj-m := gx10_ro.o' > Makefile
cat > gx10_ro.c <<'EOF'
// SPDX-License-Identifier: GPL-2.0-only
// GX10 diagnostic derived from Christopher Owen's dgx-spark-fan-control 0.1.5.
// Only GET capabilities, lower limit and telemetry. No recovery or setters.
#include <linux/arm_ffa.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dmi.h>
#include <linux/err.h>
#include <linux/errno.h>
#include <linux/hwmon.h>
#include <linux/jiffies.h>
#include <linux/kernel.h>
#include <linux/ktime.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pm.h>
#include <linux/reboot.h>
#include <linux/sched.h>
#include <linux/string.h>
#include <linux/thermal.h>
#include <linux/types.h>
#include <linux/uuid.h>
#include <linux/version.h>

/* asm/unaligned.h became linux/unaligned.h in 6.12. */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 12, 0)
#include <linux/unaligned.h>
#else
#include <asm/unaligned.h>
#endif

#define DGX_EC_PACKET_SUBMIT_COMMAND	0x01
#define DGX_EC_PACKET_POLL_COMMAND	0x02

#define DGX_EC_FAN_GET_CAPABILITIES	0x01
#define DGX_EC_FAN_GET_LOWER_LIMIT	0x04
#define DGX_EC_FAN_GET_TELEMETRY		0x07

#define DGX_EC_FAN_CAPABILITIES_LENGTH	10U
#define DGX_EC_FAN_LIMIT_LENGTH		2U
#define DGX_EC_FAN_TELEMETRY_LENGTH	64U
#define DGX_EC_PACKET_POLL_ATTEMPTS	100U
#define DGX_EC_PACKET_POLL_DELAY_MS	10U
#define DGX_EC_CACHE_INTERVAL_MS		1000U
#define DGX_EC_PACKET_COMPLETE		0x00
#define DGX_EC_PACKET_EC_ERROR		0x01
#define DGX_EC_PACKET_PENDING		0x02
#define DGX_EC_PACKET_SP_ESPI_READ_FAILED	0x05
#define DGX_EC_PACKET_SP_MAILBOX_BUSY	0x0a
#define DGX_EC_CAPABILITIES_REVISION	1U
#define DGX_EC_EXPECTED_FAN0_MIN_RPM	1260U
#define DGX_EC_EXPECTED_FAN0_MAX_RPM	9000U
#define DGX_EC_EXPECTED_FAN1_MIN_RPM	1890U
#define DGX_EC_EXPECTED_FAN1_MAX_RPM	13500U
#define DGX_EC_LIMIT_UNSET		U16_MAX
#define DGX_EC_LIMIT_STOPPED		0U
#define DGX_EC_MAX_PLAUSIBLE_RPM	30000U
#define DGX_EC_RESTORE_RETRY_MS		100U
#define DGX_EC_RESTORE_ATTEMPTS		3U
#define DGX_EC_SHARED_PARTITION_ID	0x8003U
#define DGX_EC_SHARED_PARTITION_PROPS	0x0109U
#define DGX_EC_RECOVERY_COOLDOWN_MS	30000U
#define DGX_EC_RECOVERY_OBSERVE_MS	100U
#define DGX_EC_OEM_READ_COMMAND		12U
#define DGX_EC_MAILBOX_STATUS		0x06000504U
#define DGX_EC_MAILBOX_RESPONSE		0x06000800U
#define DGX_EC_RTC			0x06000788U
#define DGX_EC_TRACE_LENGTH		16U
#define DGX_EC_DRIVER_VERSION		"0.1.5"

static const uuid_t dgx_ec_packet_uuid =
	UUID_INIT(0x78b04d80, 0xd21d, 0x4986,
		  0x8a, 0xcb, 0x46, 0x7b, 0x60, 0x24, 0x7a, 0xc5);

struct dgx_ec_fan_capabilities {
	u8 revision;
	u8 unit_mode;
	__le16 fan0_min;
	__le16 fan0_max;
	__le16 fan1_min;
	__le16 fan1_max;
} __packed;

/* Fixed-size, in-memory history only. Printed at a paced recovery incident. */
struct dgx_ec_trace {
	u64 seq, start_ns, submit_ns, end_ns;
	u32 polls, pending;
	int pid, cpu, transport, poll_transport, sp_status, result;
	u16 floor;
	u8 operation, input_length, output_length, first_poll, last_poll;
	bool submitted;
};

struct dgx_ec_fan_control_data {
	struct ffa_device *ffa_dev;
	struct thermal_cooling_device *cooling_dev;
	struct notifier_block reboot_notifier;
	struct mutex lock; /* Serializes every packet transaction and state change. */
	unsigned long last_updated;
	unsigned long current_state;
	u16 rpm[2];
	u16 attempted_floor;
	bool floor_uncertain;
	bool telemetry_valid;
	bool recovery_attempted;
	bool recovery_unverified;
	unsigned long next_recovery;
	u32 recovery_count;
	u64 incident, trace_seq, submissions[8], last_write_ns;
	u8 requested_operation;
	const char *request_phase;
	struct dgx_ec_trace trace[DGX_EC_TRACE_LENGTH];
};

static void dgx_ec_trace_begin(struct dgx_ec_fan_control_data *data,
			       u8 operation, bool submitted)
{
	struct dgx_ec_trace *t = &data->trace[data->trace_seq % DGX_EC_TRACE_LENGTH];

	memset(t, 0, sizeof(*t));
	t->seq = ++data->trace_seq;
	t->start_ns = ktime_get_ns();
	t->pid = task_pid_nr(current);
	t->cpu = raw_smp_processor_id();
	t->operation = operation;
	t->submitted = submitted;
	t->sp_status = -1; /* Not observed, including transport failures. */
	t->result = -EINPROGRESS;
	t->first_poll = t->last_poll = 0xff;
}

static int dgx_ec_validate_transport(struct ffa_device *ffa_dev,
				     const uuid_t *uuid)
{
	u32 ffa_version;

	if (!uuid_equal(&ffa_dev->uuid, uuid))
		return -ENODEV;

	if (!ffa_dev->ops || !ffa_dev->ops->info_ops ||
	    !ffa_dev->ops->info_ops->api_version_get ||
	    !ffa_dev->ops->msg_ops ||
	    !ffa_dev->ops->msg_ops->sync_send_receive2)
		return -EOPNOTSUPP;

	ffa_version = ffa_dev->ops->info_ops->api_version_get();
	dev_info(&ffa_dev->dev,
		 "packet service partition=%#x properties=%#x FF-A=%u.%u\n",
		 ffa_dev->vm_id, ffa_dev->properties,
		 FFA_MAJOR_VERSION(ffa_version), FFA_MINOR_VERSION(ffa_version));

	if (ffa_version != FFA_VERSION_1_2 || ffa_dev->mode_32bit ||
	    ffa_dev->vm_id != DGX_EC_SHARED_PARTITION_ID ||
	    ffa_dev->properties != DGX_EC_SHARED_PARTITION_PROPS)
		return -EOPNOTSUPP;

	return 0;
}

static int dgx_ec_packet_poll(struct ffa_device *ffa_dev, u8 *state,
			      void *output, size_t output_length)
{
	struct ffa_send_direct_data2 message = { 0 };
	u8 *raw = (u8 *)message.data;
	int ret;

	raw[0] = DGX_EC_PACKET_POLL_COMMAND;
	ret = ffa_dev->ops->msg_ops->sync_send_receive2(ffa_dev, &message);
	if (ret)
		return ret;

	*state = raw[0];
	if (*state == DGX_EC_PACKET_COMPLETE && output_length)
		memcpy(output, raw + 1, output_length);

	return 0;
}

static int dgx_ec_submit_status(struct dgx_ec_fan_control_data *data,
				struct ffa_send_direct_data2 *message)
{
	struct ffa_device *ffa_dev = data->ffa_dev;
	struct dgx_ec_trace *t;
	u8 *raw = (u8 *)message->data;
	u8 operation = raw[1];
	int ret;

	data->request_phase = "completion";
	dgx_ec_trace_begin(data, operation, true);
	t = &data->trace[(data->trace_seq - 1) % DGX_EC_TRACE_LENGTH];
	t->input_length = raw[2];
	t->output_length = raw[3];
	if (operation < ARRAY_SIZE(data->submissions))
		data->submissions[operation]++;
	if (raw[2] || (operation != 1 && operation != 4 && operation != 7))
		return -EPERM;
	ret = ffa_dev->ops->msg_ops->sync_send_receive2(ffa_dev, message);
	t->end_ns = ktime_get_ns();
	t->submit_ns = t->end_ns - t->start_ns;
	t->transport = ret;
	t->result = ret;
	if (ret) {
		dev_warn_ratelimited(&ffa_dev->dev,
			"FF-A submit operation=%#x failed: %d\n",
			operation, ret);
		return ret;
	}

	ret = get_unaligned_le32(raw);
	t->sp_status = ret;
	if (ret)
		dev_warn_ratelimited(&ffa_dev->dev,
			"packet submit operation=%#x status=%#x\n",
			operation, ret);
	if (ret == DGX_EC_PACKET_SP_ESPI_READ_FAILED)
		ret = -EIO;
	else if (ret == DGX_EC_PACKET_SP_MAILBOX_BUSY)
		ret = -EBUSY;
	else if (ret)
		ret = -EREMOTEIO;
	t->result = ret;
	return ret;
}

static int dgx_ec_wait_for_completion(struct dgx_ec_fan_control_data *data,
				      void *output, size_t output_length)
{
	struct ffa_device *ffa_dev = data->ffa_dev;
	struct dgx_ec_trace *t = &data->trace[(data->trace_seq - 1) % DGX_EC_TRACE_LENGTH];
	unsigned int attempt;
	u8 state = 0xff;
	int ret;

	for (attempt = 0; attempt < DGX_EC_PACKET_POLL_ATTEMPTS; attempt++) {
		ret = dgx_ec_packet_poll(ffa_dev, &state, output, output_length);
		t->poll_transport = ret;
		t->polls++;
		if (ret)
			goto done;
		if (t->polls == 1)
			t->first_poll = state;
		t->last_poll = state;
		if (state == DGX_EC_PACKET_COMPLETE)
			goto done;
		if (state == DGX_EC_PACKET_EC_ERROR) {
			ret = -EREMOTEIO;
			goto done;
		}
		if (state != DGX_EC_PACKET_PENDING) {
			dev_warn_ratelimited(&ffa_dev->dev,
				"packet poll op=%#x returned unknown state=%#x\n",
				t->operation, state);
			ret = -EBADMSG;
			goto done;
		}
		t->pending++;
		msleep(DGX_EC_PACKET_POLL_DELAY_MS);
	}

	dev_warn_ratelimited(&ffa_dev->dev,
		"packet poll timed out: tx=%llu op=%#x phase=%s state=%#x after %u polls\n",
		t->seq, t->operation, t->submitted ? "completion" : "preflight",
		state, DGX_EC_PACKET_POLL_ATTEMPTS);
	ret = -ETIMEDOUT;
done:
	t->result = ret;
	t->end_ns = ktime_get_ns();
	return ret;
}

static int dgx_ec_submit_read(struct dgx_ec_fan_control_data *data, u8 operation,
			      size_t output_length, void *output)
{
	struct ffa_send_direct_data2 message = { 0 };
	u8 *raw = (u8 *)message.data;
	int ret;

	raw[0] = DGX_EC_PACKET_SUBMIT_COMMAND;
	raw[1] = operation;
	raw[3] = output_length;
	ret = dgx_ec_submit_status(data, &message);
	if (ret)
		return ret;
	return dgx_ec_wait_for_completion(data, output, output_length);
}
static int dgx_ec_read_operation(struct dgx_ec_fan_control_data *data, u8 operation,
				 void *output)
{
	size_t output_length;
	
	int ret;

	switch (operation) {
	case DGX_EC_FAN_GET_CAPABILITIES:
		output_length = DGX_EC_FAN_CAPABILITIES_LENGTH;
		break;
	case DGX_EC_FAN_GET_LOWER_LIMIT:
		output_length = DGX_EC_FAN_LIMIT_LENGTH;
		break;
	case DGX_EC_FAN_GET_TELEMETRY:
		output_length = DGX_EC_FAN_TELEMETRY_LENGTH;
		break;
	default:
		return -EPERM;
	}

	data->request_phase = "preflight";
	dgx_ec_trace_begin(data, operation, false);
	ret = dgx_ec_wait_for_completion(data, NULL, 0);
	if (ret)
		return ret;
	return dgx_ec_submit_read(data, operation, output_length, output);
}
static int dgx_ec_read_lower_floor(struct dgx_ec_fan_control_data *data,
				   u16 *floor)
{
	u8 limit_data[DGX_EC_FAN_LIMIT_LENGTH];
	int ret;

	ret = dgx_ec_read_operation(data,
				    DGX_EC_FAN_GET_LOWER_LIMIT, limit_data);
	if (!ret)
		*floor = get_unaligned_le16(limit_data);

	return ret;
}

static int dgx_ec_read_capabilities(struct dgx_ec_fan_control_data *data)
{
	struct dgx_ec_fan_capabilities capabilities;
	int ret;

	ret = dgx_ec_read_operation(data,
				    DGX_EC_FAN_GET_CAPABILITIES,
				    &capabilities);
	if (ret)
		return ret;

	if (capabilities.revision != DGX_EC_CAPABILITIES_REVISION ||
	    capabilities.unit_mode != 0 ||
	    le16_to_cpu(capabilities.fan0_min) !=
		DGX_EC_EXPECTED_FAN0_MIN_RPM ||
	    le16_to_cpu(capabilities.fan0_max) !=
		DGX_EC_EXPECTED_FAN0_MAX_RPM ||
	    le16_to_cpu(capabilities.fan1_min) !=
		DGX_EC_EXPECTED_FAN1_MIN_RPM ||
	    le16_to_cpu(capabilities.fan1_max) !=
		DGX_EC_EXPECTED_FAN1_MAX_RPM) {
		/* Name what the EC answered: the refusal alone does not say which field. */
		dev_err(&data->ffa_dev->dev,
			"capabilities read revision=%u unit_mode=%u fan0=%u..%u fan1=%u..%u; pinned revision=%u unit_mode=0 fan0=%u..%u fan1=%u..%u\n",
			capabilities.revision, capabilities.unit_mode,
			le16_to_cpu(capabilities.fan0_min),
			le16_to_cpu(capabilities.fan0_max),
			le16_to_cpu(capabilities.fan1_min),
			le16_to_cpu(capabilities.fan1_max),
			DGX_EC_CAPABILITIES_REVISION,
			DGX_EC_EXPECTED_FAN0_MIN_RPM,
			DGX_EC_EXPECTED_FAN0_MAX_RPM,
			DGX_EC_EXPECTED_FAN1_MIN_RPM,
			DGX_EC_EXPECTED_FAN1_MAX_RPM);
		return -EBADMSG;
	}

	dev_info(&data->ffa_dev->dev,
		 "pinned RPM capabilities fan0=%u..%u fan1=%u..%u\n",
		 DGX_EC_EXPECTED_FAN0_MIN_RPM,
		 DGX_EC_EXPECTED_FAN0_MAX_RPM,
		 DGX_EC_EXPECTED_FAN1_MIN_RPM,
		 DGX_EC_EXPECTED_FAN1_MAX_RPM);
	return 0;
}

static int dgx_ec_refresh(struct dgx_ec_fan_control_data *data)
{
	u8 telemetry[DGX_EC_FAN_TELEMETRY_LENGTH];
	u16 fan0_rpm;
	u16 fan1_rpm;
	int ret;

	if (data->telemetry_valid &&
	    time_before(jiffies, data->last_updated +
			msecs_to_jiffies(DGX_EC_CACHE_INTERVAL_MS)))
		return 0;

	ret = dgx_ec_read_operation(data,
				    DGX_EC_FAN_GET_TELEMETRY, telemetry);
	if (ret)
		return ret;

	fan0_rpm = get_unaligned_le16(telemetry + 4);
	fan1_rpm = get_unaligned_le16(telemetry + 6);
	if (fan0_rpm > DGX_EC_MAX_PLAUSIBLE_RPM ||
	    fan1_rpm > DGX_EC_MAX_PLAUSIBLE_RPM) {
		dev_warn_ratelimited(&data->ffa_dev->dev,
			"telemetry read fan1=%u fan2=%u RPM, above the plausible %u\n",
			fan0_rpm, fan1_rpm, DGX_EC_MAX_PLAUSIBLE_RPM);
		return -EBADMSG;
	}

	data->rpm[0] = fan0_rpm;
	data->rpm[1] = fan1_rpm;
	data->last_updated = jiffies;
	data->telemetry_valid = true;
	return 0;
}



static char result[160] = "STOP no probe";
module_param_string(result, result, sizeof(result), 0444);
static int gx_probe(struct ffa_device *f)
{
	struct dgx_ec_fan_control_data *d;
	int r;
	u16 floor;
	const char *stage = "transport";
	if (strcmp(dev_name(&f->dev), "arm-ffa-18"))
		return -ENODEV;
	r = dgx_ec_validate_transport(f, &dgx_ec_packet_uuid);
	if (r) goto failed;
	d = devm_kzalloc(&f->dev, sizeof(*d), GFP_KERNEL);
	if (!d) return -ENOMEM;
	d->ffa_dev = f;
	mutex_init(&d->lock);
	stage = "capabilities";
	r = dgx_ec_read_capabilities(d);
	if (r) goto failed;
	stage = "floor";
	r = dgx_ec_read_lower_floor(d, &floor);
	if (r) goto failed;
	stage = "telemetry";
	r = dgx_ec_refresh(d);
	if (r) goto failed;
	scnprintf(result, sizeof(result), "OK floor=%#x RPM=%u,%u", floor, d->rpm[0], d->rpm[1]);
	pr_info("gx10_ro: OK floor=%#x RPM=%u,%u\n", floor, d->rpm[0], d->rpm[1]);
	return 0;
failed:
	scnprintf(result, sizeof(result), "STOP %s err=%d", stage, r);
	pr_err("gx10_ro: STOP %s err=%d\n", stage, r);
	return r;
}
static void gx_remove(struct ffa_device *f) {}
static const struct ffa_device_id dgx_ec_fan_control_ids[] = {
	{ UUID_INIT(0x78b04d80, 0xd21d, 0x4986,
		    0x8a, 0xcb, 0x46, 0x7b, 0x60, 0x24, 0x7a, 0xc5) },
	{}
};


static struct ffa_driver gx_driver = {
	.name = "gx10-ro", .probe = gx_probe, .remove = gx_remove,
	.id_table = dgx_ec_fan_control_ids,
};
static int __init gx_init(void)
{
	if (!dmi_match(DMI_BOARD_NAME, "GX10") ||
	    !dmi_match(DMI_SYS_VENDOR, "ASUSTeK COMPUTER INC."))
		return -ENODEV;
	return ffa_register(&gx_driver);
}
static void __exit gx_exit(void) { ffa_unregister(&gx_driver); }
module_init(gx_init);
module_exit(gx_exit);
MODULE_LICENSE("GPL");
MODULE_AUTHOR("Christopher Owen (upstream), GX10 diagnostic adaptation");
MODULE_DESCRIPTION("ASUS GX10 FF-A one-shot fan telemetry");

EOF
make -C "/lib/modules/$k/build" M="$d" modules
key=/var/lib/shim-signed/mok/MOK
echo 'MOK check'
sudo mokutil --test-key "$key.der" || {
  echo "mokutil rc=$? — checking signer before load"
}
echo 'Signing'
sudo "/lib/modules/$k/build/scripts/sign-file" sha256 "$key.priv" "$key.der" "$d/gx10_ro.ko"
echo "Signer: $(modinfo -F signer ./gx10_ro.ko)"
echo 'Loading'
since=$(date '+%F %T')
sudo insmod "$d/gx10_ro.ko"
trap 'sudo rmmod gx10_ro && echo "Unloaded gx10_ro"' EXIT
cat /sys/module/gx10_ro/parameters/result
echo
sudo journalctl -k --since "$since" --no-pager | grep -Ei 'gx10[-_]ro|arm-ffa-18|capabilities|fan_control' || true
[[ $(readlink "$dev/driver") == */gx10-ro ]] || { echo "STOP: probe refused"; exit 1; }
