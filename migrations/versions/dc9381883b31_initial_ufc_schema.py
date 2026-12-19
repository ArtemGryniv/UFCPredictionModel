"""Initial UFC schema

Revision ID: dc9381883b31
Revises:
Create Date: 2026-12-19 01:13:19.027550

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'dc9381883b31'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('events',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('ufcstats_id', sa.String(length=16), nullable=False),
    sa.Column('name', sa.String(), nullable=False),
    sa.Column('event_date', sa.Date(), nullable=False),
    sa.Column('location', sa.String(), nullable=True),
    sa.Column('event_url', sa.String(), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_events')),
    sa.UniqueConstraint('event_url', name=op.f('uq_events_event_url')),
    sa.UniqueConstraint('ufcstats_id', name=op.f('uq_events_ufcstats_id'))
    )
    op.create_index(op.f('ix_events_event_date'), 'events', ['event_date'], unique=False)
    op.create_table('fighters',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('ufcstats_id', sa.String(length=16), nullable=True),
    sa.Column('provisional_key', sa.String(), nullable=True),
    sa.Column('name', sa.String(), nullable=False),
    sa.Column('date_of_birth', sa.Date(), nullable=True),
    sa.Column('height_inches', sa.Float(), nullable=True),
    sa.Column('reach_inches', sa.Float(), nullable=True),
    sa.Column('weight_lbs', sa.Float(), nullable=True),
    sa.Column('stance', sa.String(), nullable=True),
    sa.Column('profile_url', sa.String(), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("ufcstats_id ~ '^[0-9a-f]{16}$'", name=op.f('ck_fighters_source_id')),
    sa.CheckConstraint('height_inches > 0 AND reach_inches > 0 AND weight_lbs > 0', name=op.f('ck_fighters_measurements')),
    sa.CheckConstraint('num_nonnulls(ufcstats_id, provisional_key) = 1', name=op.f('ck_fighters_one_identity')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_fighters')),
    sa.UniqueConstraint('profile_url', name=op.f('uq_fighters_profile_url')),
    sa.UniqueConstraint('provisional_key', name=op.f('uq_fighters_provisional_key')),
    sa.UniqueConstraint('ufcstats_id', name=op.f('uq_fighters_ufcstats_id'))
    )
    op.create_index(op.f('ix_fighters_name'), 'fighters', ['name'], unique=False)
    op.create_table('import_runs',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('status', sa.String(), nullable=False),
    sa.Column('source_hashes', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('rows_inserted', sa.Integer(), server_default='0', nullable=False),
    sa.Column('rows_updated', sa.Integer(), server_default='0', nullable=False),
    sa.Column('rows_rejected', sa.Integer(), server_default='0', nullable=False),
    sa.CheckConstraint("status IN ('RUNNING','COMPLETED','FAILED')", name=op.f('ck_import_runs_status')),
    sa.CheckConstraint('finished_at >= started_at', name=op.f('ck_import_runs_duration')),
    sa.CheckConstraint('rows_inserted >= 0 AND rows_updated >= 0 AND rows_rejected >= 0', name=op.f('ck_import_runs_counts')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_import_runs'))
    )
    op.create_table('model_versions',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('version', sa.String(), nullable=False),
    sa.Column('algorithm', sa.String(), nullable=False),
    sa.Column('feature_version', sa.String(), nullable=False),
    sa.Column('feature_columns', postgresql.ARRAY(sa.String()), nullable=False),
    sa.Column('hyperparameters', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('dependency_versions', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('training_start', sa.Date(), nullable=False),
    sa.Column('training_end', sa.Date(), nullable=False),
    sa.Column('training_fights', sa.Integer(), nullable=False),
    sa.Column('artifact_path', sa.String(), nullable=False),
    sa.Column('artifact_sha256', sa.String(), nullable=False),
    sa.Column('dataset_sha256', sa.String(), nullable=False),
    sa.Column('is_active', sa.Boolean(), server_default='false', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("artifact_sha256 ~ '^[0-9a-f]{64}$' AND dataset_sha256 ~ '^[0-9a-f]{64}$'", name=op.f('ck_model_versions_hashes')),
    sa.CheckConstraint('cardinality(feature_columns) > 0', name=op.f('ck_model_versions_features')),
    sa.CheckConstraint('training_start <= training_end AND training_fights > 0', name=op.f('ck_model_versions_training')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_model_versions')),
    sa.UniqueConstraint('version', name=op.f('uq_model_versions_version'))
    )
    op.create_index('uq_active_model', 'model_versions', ['is_active'], unique=True, postgresql_where=sa.text('is_active'))
    op.create_table('bouts',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('ufcstats_id', sa.String(length=16), nullable=False),
    sa.Column('event_id', sa.BigInteger(), nullable=False),
    sa.Column('weight_class', sa.String(), nullable=False),
    sa.Column('outcome_type', sa.String(), nullable=False),
    sa.Column('method', sa.String(), nullable=True),
    sa.Column('ending_round', sa.Integer(), nullable=True),
    sa.Column('ending_time_seconds', sa.Integer(), nullable=True),
    sa.Column('time_format', sa.String(), nullable=True),
    sa.Column('referee', sa.String(), nullable=True),
    sa.Column('details', sa.String(), nullable=True),
    sa.Column('fight_url', sa.String(), nullable=False),
    sa.CheckConstraint("outcome_type IN ('DECISIVE','DRAW','NO_CONTEST')", name=op.f('ck_bouts_outcome')),
    sa.CheckConstraint('ending_round > 0 AND ending_time_seconds >= 0', name=op.f('ck_bouts_duration')),
    sa.ForeignKeyConstraint(['event_id'], ['events.id'], name=op.f('fk_bouts_event_id_events')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_bouts')),
    sa.UniqueConstraint('fight_url', name=op.f('uq_bouts_fight_url')),
    sa.UniqueConstraint('ufcstats_id', name=op.f('uq_bouts_ufcstats_id'))
    )
    op.create_index(op.f('ix_bouts_event_id'), 'bouts', ['event_id'], unique=False)
    op.create_table('feature_snapshots',
    sa.Column('fighter_id', sa.BigInteger(), nullable=False),
    sa.Column('as_of_date', sa.Date(), nullable=False),
    sa.Column('feature_version', sa.String(), nullable=False),
    sa.Column('data_through', sa.Date(), nullable=False),
    sa.Column('age_years', sa.Float(), nullable=True),
    sa.Column('height_inches', sa.Float(), nullable=True),
    sa.Column('reach_inches', sa.Float(), nullable=True),
    sa.Column('prior_fights', sa.Integer(), nullable=False),
    sa.Column('prior_wins', sa.Integer(), nullable=False),
    sa.Column('prior_losses', sa.Integer(), nullable=False),
    sa.Column('prior_win_rate', sa.Float(), nullable=True),
    sa.Column('last_fight_date', sa.Date(), nullable=True),
    sa.Column('days_since_last_fight', sa.Integer(), nullable=True),
    sa.Column('prediction_eligible', sa.Boolean(), nullable=False),
    sa.Column('data_quality_flags', postgresql.ARRAY(sa.String()), server_default='{}', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('(prior_fights = 0 AND prior_win_rate IS NULL) OR (prior_fights > 0 AND prior_win_rate IS NOT NULL AND prior_win_rate BETWEEN 0 AND 1)', name=op.f('ck_feature_snapshots_win_rate')),
    sa.CheckConstraint('age_years > 0 AND height_inches > 0 AND reach_inches > 0', name=op.f('ck_feature_snapshots_measurements')),
    sa.CheckConstraint('data_through < as_of_date AND last_fight_date <= data_through', name=op.f('ck_feature_snapshots_past_only')),
    sa.CheckConstraint('days_since_last_fight IS NOT DISTINCT FROM (as_of_date - last_fight_date)', name=op.f('ck_feature_snapshots_inactivity')),
    sa.CheckConstraint('prior_wins >= 0 AND prior_losses >= 0 AND prior_fights = prior_wins + prior_losses', name=op.f('ck_feature_snapshots_record')),
    sa.ForeignKeyConstraint(['fighter_id'], ['fighters.id'], name=op.f('fk_feature_snapshots_fighter_id_fighters')),
    sa.PrimaryKeyConstraint('fighter_id', 'as_of_date', 'feature_version', name=op.f('pk_feature_snapshots'))
    )
    op.create_index('ix_snapshot_version_date', 'feature_snapshots', ['feature_version', 'as_of_date'], unique=False)
    op.create_table('import_errors',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('import_run_id', sa.BigInteger(), nullable=False),
    sa.Column('source_file', sa.String(), nullable=False),
    sa.Column('source_row', sa.Integer(), nullable=True),
    sa.Column('error_message', sa.String(), nullable=False),
    sa.Column('raw_data', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.CheckConstraint('source_row > 0', name=op.f('ck_import_errors_row_number')),
    sa.ForeignKeyConstraint(['import_run_id'], ['import_runs.id'], name=op.f('fk_import_errors_import_run_id_import_runs')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_import_errors'))
    )
    op.create_index(op.f('ix_import_errors_import_run_id'), 'import_errors', ['import_run_id'], unique=False)
    op.create_table('model_evaluations',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('model_id', sa.BigInteger(), nullable=False),
    sa.Column('evaluation_type', sa.String(), nullable=False),
    sa.Column('test_start', sa.Date(), nullable=False),
    sa.Column('test_end', sa.Date(), nullable=False),
    sa.Column('test_fights', sa.Integer(), nullable=False),
    sa.Column('evaluation_rows', sa.Integer(), nullable=False),
    sa.Column('accuracy', sa.Float(), nullable=False),
    sa.Column('log_loss', sa.Float(), nullable=False),
    sa.Column('brier_score', sa.Float(), nullable=False),
    sa.Column('roc_auc', sa.Float(), nullable=True),
    sa.Column('baseline_metrics', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('calibration', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('accuracy BETWEEN 0 AND 1 AND log_loss >= 0 AND brier_score BETWEEN 0 AND 1 AND roc_auc BETWEEN 0 AND 1', name=op.f('ck_model_evaluations_metrics')),
    sa.CheckConstraint('test_start <= test_end AND test_fights > 0 AND evaluation_rows >= test_fights', name=op.f('ck_model_evaluations_sample')),
    sa.ForeignKeyConstraint(['model_id'], ['model_versions.id'], name=op.f('fk_model_evaluations_model_id_model_versions')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_model_evaluations'))
    )
    op.create_index(op.f('ix_model_evaluations_model_id'), 'model_evaluations', ['model_id'], unique=False)
    op.create_table('bout_fighters',
    sa.Column('bout_id', sa.BigInteger(), nullable=False),
    sa.Column('fighter_id', sa.BigInteger(), nullable=False),
    sa.Column('side', sa.String(length=1), nullable=False),
    sa.Column('result', sa.String(), nullable=False),
    sa.CheckConstraint("result IN ('WIN','LOSS','DRAW','NO_CONTEST')", name=op.f('ck_bout_fighters_result')),
    sa.CheckConstraint("side IN ('A','B')", name=op.f('ck_bout_fighters_side')),
    sa.ForeignKeyConstraint(['bout_id'], ['bouts.id'], name=op.f('fk_bout_fighters_bout_id_bouts')),
    sa.ForeignKeyConstraint(['fighter_id'], ['fighters.id'], name=op.f('fk_bout_fighters_fighter_id_fighters')),
    sa.PrimaryKeyConstraint('bout_id', 'fighter_id', name=op.f('pk_bout_fighters')),
    sa.UniqueConstraint('bout_id', 'side', name=op.f('uq_bout_fighters_bout_id'))
    )
    op.create_index(op.f('ix_bout_fighters_fighter_id'), 'bout_fighters', ['fighter_id'], unique=False)
    op.create_table('round_stats',
    sa.Column('bout_id', sa.BigInteger(), nullable=False),
    sa.Column('fighter_id', sa.BigInteger(), nullable=False),
    sa.Column('round_number', sa.Integer(), nullable=False),
    sa.Column('knockdowns', sa.Integer(), nullable=True),
    sa.Column('submission_attempts', sa.Integer(), nullable=True),
    sa.Column('reversals', sa.Integer(), nullable=True),
    sa.Column('control_seconds', sa.Integer(), nullable=True),
    sa.Column('sig_strikes_landed', sa.Integer(), nullable=True),
    sa.Column('sig_strikes_attempted', sa.Integer(), nullable=True),
    sa.Column('total_strikes_landed', sa.Integer(), nullable=True),
    sa.Column('total_strikes_attempted', sa.Integer(), nullable=True),
    sa.Column('takedowns_landed', sa.Integer(), nullable=True),
    sa.Column('takedowns_attempted', sa.Integer(), nullable=True),
    sa.Column('head_landed', sa.Integer(), nullable=True),
    sa.Column('head_attempted', sa.Integer(), nullable=True),
    sa.Column('body_landed', sa.Integer(), nullable=True),
    sa.Column('body_attempted', sa.Integer(), nullable=True),
    sa.Column('leg_landed', sa.Integer(), nullable=True),
    sa.Column('leg_attempted', sa.Integer(), nullable=True),
    sa.Column('distance_landed', sa.Integer(), nullable=True),
    sa.Column('distance_attempted', sa.Integer(), nullable=True),
    sa.Column('clinch_landed', sa.Integer(), nullable=True),
    sa.Column('clinch_attempted', sa.Integer(), nullable=True),
    sa.Column('ground_landed', sa.Integer(), nullable=True),
    sa.Column('ground_attempted', sa.Integer(), nullable=True),
    sa.CheckConstraint('body_landed >= 0 AND body_attempted >= 0 AND body_landed <= body_attempted', name=op.f('ck_round_stats_body')),
    sa.CheckConstraint('clinch_landed >= 0 AND clinch_attempted >= 0 AND clinch_landed <= clinch_attempted', name=op.f('ck_round_stats_clinch')),
    sa.CheckConstraint('distance_landed >= 0 AND distance_attempted >= 0 AND distance_landed <= distance_attempted', name=op.f('ck_round_stats_distance')),
    sa.CheckConstraint('ground_landed >= 0 AND ground_attempted >= 0 AND ground_landed <= ground_attempted', name=op.f('ck_round_stats_ground')),
    sa.CheckConstraint('head_landed >= 0 AND head_attempted >= 0 AND head_landed <= head_attempted', name=op.f('ck_round_stats_head')),
    sa.CheckConstraint('knockdowns >= 0 AND reversals >= 0 AND submission_attempts >= 0', name=op.f('ck_round_stats_counts')),
    sa.CheckConstraint('leg_landed >= 0 AND leg_attempted >= 0 AND leg_landed <= leg_attempted', name=op.f('ck_round_stats_leg')),
    sa.CheckConstraint('round_number > 0 AND control_seconds >= 0', name=op.f('ck_round_stats_round_time')),
    sa.CheckConstraint('sig_strikes_landed >= 0 AND sig_strikes_attempted >= 0 AND sig_strikes_landed <= sig_strikes_attempted', name=op.f('ck_round_stats_sig_strikes')),
    sa.CheckConstraint('takedowns_landed >= 0 AND takedowns_attempted >= 0 AND takedowns_landed <= takedowns_attempted', name=op.f('ck_round_stats_takedowns')),
    sa.CheckConstraint('total_strikes_landed >= 0 AND total_strikes_attempted >= 0 AND total_strikes_landed <= total_strikes_attempted', name=op.f('ck_round_stats_total_strikes')),
    sa.ForeignKeyConstraint(['bout_id', 'fighter_id'], ['bout_fighters.bout_id', 'bout_fighters.fighter_id'], name=op.f('fk_round_stats_bout_id_bout_fighters')),
    sa.PrimaryKeyConstraint('bout_id', 'fighter_id', 'round_number', name=op.f('pk_round_stats'))
    )



    # The bout and both participants can be inserted in any order allowed by
    # their foreign keys. Validate the complete result at transaction end.
    op.execute("""
        CREATE FUNCTION validate_bout(target_id bigint) RETURNS void AS $$
        DECLARE
            outcome varchar;
            results text[];
        BEGIN
            SELECT outcome_type INTO outcome FROM bouts
            WHERE id = target_id FOR NO KEY UPDATE;
            IF NOT FOUND THEN
                RETURN;
            END IF;

            SELECT array_agg(result::text ORDER BY result) INTO results
            FROM bout_fighters WHERE bout_id = target_id;

            IF results IS DISTINCT FROM (CASE outcome
                WHEN 'DECISIVE' THEN ARRAY['LOSS', 'WIN']
                WHEN 'DRAW' THEN ARRAY['DRAW', 'DRAW']
                WHEN 'NO_CONTEST' THEN ARRAY['NO_CONTEST', 'NO_CONTEST']
            END) THEN
                RAISE EXCEPTION 'Bout % needs two results matching %', target_id, outcome
                    USING ERRCODE = '23514';
            END IF;
        END;
        $$ LANGUAGE plpgsql
    """)
    op.execute("""
        CREATE FUNCTION check_bout_results() RETURNS trigger AS $$
        BEGIN
            IF TG_TABLE_NAME = 'bouts' THEN
                PERFORM validate_bout(NEW.id);
            ELSE
                IF TG_OP <> 'INSERT' THEN
                    PERFORM validate_bout(OLD.bout_id);
                END IF;
                IF TG_OP <> 'DELETE' THEN
                    PERFORM validate_bout(NEW.bout_id);
                END IF;
            END IF;
            RETURN NULL;
        END;
        $$ LANGUAGE plpgsql
    """)
    op.execute("""
        CREATE CONSTRAINT TRIGGER check_outcome AFTER INSERT OR UPDATE ON bouts
        DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_bout_results()
    """)
    op.execute("""
        CREATE CONSTRAINT TRIGGER check_participants AFTER INSERT OR UPDATE OR DELETE ON bout_fighters
        DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_bout_results()
    """)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TRIGGER check_participants ON bout_fighters")
    op.execute("DROP TRIGGER check_outcome ON bouts")
    op.execute("DROP FUNCTION check_bout_results()")
    op.execute("DROP FUNCTION validate_bout(bigint)")
    op.drop_table('round_stats')
    op.drop_index(op.f('ix_bout_fighters_fighter_id'), table_name='bout_fighters')
    op.drop_table('bout_fighters')
    op.drop_index(op.f('ix_model_evaluations_model_id'), table_name='model_evaluations')
    op.drop_table('model_evaluations')
    op.drop_index(op.f('ix_import_errors_import_run_id'), table_name='import_errors')
    op.drop_table('import_errors')
    op.drop_index('ix_snapshot_version_date', table_name='feature_snapshots')
    op.drop_table('feature_snapshots')
    op.drop_index(op.f('ix_bouts_event_id'), table_name='bouts')
    op.drop_table('bouts')
    op.drop_index('uq_active_model', table_name='model_versions', postgresql_where=sa.text('is_active'))
    op.drop_table('model_versions')
    op.drop_table('import_runs')
    op.drop_index(op.f('ix_fighters_name'), table_name='fighters')
    op.drop_table('fighters')
    op.drop_index(op.f('ix_events_event_date'), table_name='events')
    op.drop_table('events')
